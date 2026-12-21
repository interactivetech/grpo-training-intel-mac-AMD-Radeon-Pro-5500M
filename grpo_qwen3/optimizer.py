"""RAM-offloaded AdamW for full-parameter optimization on AMD/MPS.

The GPU keeps only BF16/BF16-equivalent trainable model parameters (and
autograd gradients during backward). The FP32 master weights and both AdamW
moment buffers live on system RAM (CPU tensors). Each optimizer step copies
gradients to CPU FP32, performs AdamW on CPU, then copies updated master
weights back to the GPU parameter tensors in bounded chunks so no large FP32
temporary is allocated on the 8 GB GPU.
"""

import math
import torch


class OffloadedAdamW:
    def __init__(
        self,
        params,
        lr=1e-5,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.0,
        chunk_size=1_000_000,
        param_names=None,
        cpu_quantize=True,
        update_diagnostics=False,
    ):
        self.params = list(params)
        if not self.params:
            raise ValueError("Optimizer requires parameters.")
        self.cpu_quantize = bool(cpu_quantize)
        self.update_diagnostics = bool(update_diagnostics)
        self.lr = float(lr)
        self.betas = tuple(float(b) for b in betas)
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.chunk_size = int(chunk_size)
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")

        self.step_count = 0
        self.param_names = param_names or [f"param_{i}" for i in range(len(self.params))]
        self.master_weights = [
            p.detach().cpu().float().clone() for p in self.params
        ]
        self.exp_avg = [torch.zeros_like(m) for m in self.master_weights]
        self.exp_avg_sq = [torch.zeros_like(m) for m in self.master_weights]
        self.device = self.params[0].device
        self.dtype = self.params[0].dtype

        self._validate_params()

    def _validate_params(self):
        for i, p in enumerate(self.params):
            if not p.requires_grad:
                raise ValueError(f"Parameter {i} ({self.param_names[i]}) is not trainable.")
            if p.device != self.device or p.device.type not in {"mps", "cpu"}:
                raise ValueError(f"Parameter {i} must be on the common CPU/MPS device, got {p.device}.")
            if not p.is_contiguous():
                raise ValueError(f"Parameter {i} must be contiguous.")
            if p.numel() != self.master_weights[i].numel():
                raise ValueError(f"Master weight size mismatch for parameter {i}.")
            if tuple(p.shape) != tuple(self.master_weights[i].shape):
                raise ValueError(f"Master weight shape mismatch for parameter {i}.")

    def zero_grad(self, set_to_none=True):
        for p in self.params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    @torch.no_grad()
    def step(self, grad_clip=None, *, grads_cpu=None, grad_multiplier=1.0):
        """Perform one AdamW update from gradients currently accumulated on GPU."""
        if not self.params:
            return {"grad_norm": 0.0, "clip_coef": 1.0, "params_with_grad": 0}

        # Move gradients to CPU FP32. No optimizer state or master weights are
        # ever stored on the GPU; GPU gradients remain BF16.
        if grads_cpu is None:
            # clone CPU FP32 inputs as well, so clipping never mutates p.grad.
            grads_cpu = [p.grad.detach().to("cpu", dtype=torch.float32, copy=True)
                         if p.grad is not None else None for p in self.params]
        if len(grads_cpu) != len(self.params):
            raise ValueError("Unexpected external gradient count.")
        if not math.isfinite(grad_multiplier) or grad_multiplier <= 0:
            raise ValueError("grad_multiplier must be positive and finite.")
        if grad_multiplier != 1.0:
            for g in grads_cpu:
                if g is not None:
                    g.mul_(grad_multiplier)

        # Global gradient norm, optional clipping (CPU FP32).
        total_sq = 0.0
        for g in grads_cpu:
            if g is not None:
                # float(g.pow(2).sum()) is computed on CPU and avoids lowering
                # precision of the norm sum.
                total_sq += float(g.pow(2).sum().item())
        grad_norm = total_sq ** 0.5
        if not math.isfinite(grad_norm):
            raise RuntimeError(
                f"Non-finite gradient norm encountered ({grad_norm}); numerical stability failed."
            )
        params_with_grad = sum(1 for g in grads_cpu if g is not None)
        if grad_norm == 0.0:
            # No learning signal in this accumulation window. Do not advance
            # AdamW moments or bias-correction step counter for a zero gradient.
            return {
                "grad_norm": grad_norm,
                "clip_coef": 1.0,
                "params_with_grad": params_with_grad,
                "skipped_zero_grad": True,
            }
        clip_coef = 1.0
        if grad_clip is not None and grad_clip > 0.0 and grad_norm > grad_clip:
            clip_coef = grad_clip / (grad_norm + 1e-12)
            for g in grads_cpu:
                if g is not None:
                    g.mul_(clip_coef)

        self.step_count += 1
        t = self.step_count
        beta1, beta2 = self.betas
        bias_correction1 = 1.0 - beta1 ** t
        bias_correction2 = 1.0 - beta2 ** t

        params_with_grad = 0
        changed_elements = 0
        quantized_update_sq = master_update_sq = 0.0
        for i, p in enumerate(self.params):
            g = grads_cpu[i]
            if g is None:
                continue
            params_with_grad += 1
            master = self.master_weights[i]
            m = self.exp_avg[i]
            v = self.exp_avg_sq[i]

            previous = master.clone() if self.update_diagnostics else None
            # Decoupled AdamW weight decay, then standard Adam moments.
            if self.weight_decay != 0.0:
                master.mul_(1.0 - self.lr * self.weight_decay)
            m.mul_(beta1).add_(g, alpha=1.0 - beta1)
            v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
            bias_correction2_sqrt = math.sqrt(bias_correction2)
            denom = v.sqrt().div_(bias_correction2_sqrt).add_(self.eps)
            step_size = self.lr / bias_correction1
            master.addcdiv_(m, denom, value=-step_size)

            if previous is not None:
                master_update_sq += float((master - previous).square().sum().item())
            # Copy updated FP32 master back to policy parameters in chunks.
            flat_p = p.data.view(-1)
            flat_master = master.view(-1)
            numel = master.numel()
            for start in range(0, numel, self.chunk_size):
                end = min(start + self.chunk_size, numel)
                source = flat_master[start:end]
                if self.cpu_quantize:
                    chunk = source.to(p.dtype).to(self.device)
                else:
                    chunk = source.to(self.device, dtype=p.dtype)
                if previous is not None:
                    old = previous.view(-1)[start:end].to(p.dtype)
                    new = source.to(p.dtype)
                    changed_elements += int((old != new).sum().item())
                    quantized_update_sq += float((old.float() - new.float()).square().sum().item())
                flat_p[start:end].copy_(chunk)
                del chunk

        result = {
            "grad_norm": grad_norm, "clip_coef": clip_coef,
            "params_with_grad": params_with_grad,
        }
        if self.update_diagnostics:
            result.update(changed_elements=changed_elements,
                          changed_fraction=changed_elements / sum(p.numel() for p in self.params),
                          master_update_l2=math.sqrt(master_update_sq),
                          quantized_update_l2=math.sqrt(quantized_update_sq))
        return result

    @torch.no_grad()
    def save_state(self, path):
        """Save FP32 master weights and Adam moments to CPU-backed checkpoint."""
        state = {
            "step_count": self.step_count,
            "lr": self.lr,
            "betas": self.betas,
            "eps": self.eps,
            "weight_decay": self.weight_decay,
            "chunk_size": self.chunk_size,
            "param_names": self.param_names,
            "param_shapes": [tuple(p.shape) for p in self.params],
            "master_weights": self.master_weights,
            "exp_avg": self.exp_avg,
            "exp_avg_sq": self.exp_avg_sq,
        }
        torch.save(state, path)

    @torch.no_grad()
    def load_state_dict(self, state):
        """Restore FP32 master weights and Adam moments from a checkpoint."""
        names = state.get("param_names")
        if names is not None and names != self.param_names:
            raise ValueError("Checkpoint optimizer parameter names do not match the model.")
        shapes = state.get("param_shapes")
        if shapes is not None:
            for i, shape in enumerate(shapes):
                if tuple(shape) != tuple(self.params[i].shape):
                    raise ValueError(f"Checkpoint optimizer shape mismatch at parameter {i}.")

        master = state["master_weights"]
        exp_avg = state["exp_avg"]
        exp_avg_sq = state["exp_avg_sq"]
        if len(master) != len(self.params):  # pragma: no cover
            raise ValueError("Checkpoint optimizer parameter count mismatch.")

        for i in range(len(self.params)):
            if master[i].numel() != self.params[i].numel():
                raise ValueError(f"Checkpoint master weight size mismatch at {i}")
            if exp_avg[i].numel() != self.params[i].numel():
                raise ValueError(f"Checkpoint exp_avg size mismatch at {i}")
            if exp_avg_sq[i].numel() != self.params[i].numel():
                raise ValueError(f"Checkpoint exp_avg_sq size mismatch at {i}")

        # Checkpoint tensors are already CPU FP32, so reuse their storage
        # directly instead of duplicating ~7 GB of optimizer state in RAM.
        self.master_weights = [t.to("cpu", dtype=torch.float32) for t in master]
        self.exp_avg = [t.to("cpu", dtype=torch.float32) for t in exp_avg]
        self.exp_avg_sq = [t.to("cpu", dtype=torch.float32) for t in exp_avg_sq]
        self.step_count = int(state["step_count"])
        self.lr = float(state.get("lr", self.lr))
        self.betas = tuple(float(b) for b in state.get("betas", self.betas))
        self.eps = float(state.get("eps", self.eps))
        self.weight_decay = float(state.get("weight_decay", self.weight_decay))
        self.chunk_size = int(state.get("chunk_size", self.chunk_size))

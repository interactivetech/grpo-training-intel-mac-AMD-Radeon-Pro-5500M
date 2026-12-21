"""CPU-only tensor tests; skipped if torch or transformers are not installed."""
import importlib.util
import unittest
TORCH = importlib.util.find_spec("torch") is not None
HF = importlib.util.find_spec("transformers") is not None


@unittest.skipUnless(TORCH, "torch not installed")
class TorchTests(unittest.TestCase):
    def test_clipped_surrogate(self):
        import torch
        from grpo_qwen3.objective import token_loss
        x = torch.tensor([0., 0.], requires_grad=True)
        token_loss(x, 1.0).sum().backward()
        torch.testing.assert_close(x.grad, -torch.ones_like(x))
        x = torch.tensor([0.5], requires_grad=True)
        token_loss(x, 1.0, torch.zeros_like(x)).sum().backward()
        self.assertEqual(float(x.grad.item()), 0.0)

    def test_optimizer_matches_fp32_adamw(self):
        import torch
        from grpo_qwen3.optimizer import OffloadedAdamW
        p = torch.nn.Parameter(torch.tensor([0.1, -0.2], dtype=torch.float32))
        q = torch.nn.Parameter(p.detach().clone())
        ours = OffloadedAdamW([p], lr=1e-3, weight_decay=0.01, update_diagnostics=True)
        theirs = torch.optim.AdamW([q], lr=1e-3, weight_decay=0.01)
        for _ in range(3):
            g = torch.tensor([0.4, -0.3])
            q.grad = g.clone()
            stats = ours.step(grads_cpu=[g * 8], grad_multiplier=1/8)
            theirs.step()
            torch.testing.assert_close(p, q)
            self.assertEqual(stats["params_with_grad"], 1)
        self.assertTrue(ours.step(grads_cpu=[torch.zeros_like(p)])["skipped_zero_grad"])
        self.assertEqual(ours.step_count, 3)

    @unittest.skipUnless(HF, "transformers not installed")
    def test_actually_sampled_logps(self):
        import torch
        from grpo_qwen3.rollout import SelectedLogProbs
        proc = SelectedLogProbs(0.7)
        s1 = torch.tensor([[1., 2., 0.], [2., 1., 0.]])
        s2 = torch.tensor([[0., 2., 1.], [2., 0., 1.]])
        inp = torch.tensor([[0], [0]])
        proc(inp, s1)
        inp = torch.tensor([[0,1], [0,0]])
        proc(inp, s2)
        out = torch.tensor([[0,1,2], [0,0,1]])
        expected = torch.stack(((s1/0.7).log_softmax(-1)[torch.arange(2),out[:,1]],
                                (s2/0.7).log_softmax(-1)[torch.arange(2),out[:,2]]),dim=1)
        torch.testing.assert_close(torch.tensor(proc.finish(out)), expected)

    @unittest.skipUnless(HF, "transformers not installed")
    def test_response_alignment(self):
        import torch
        from grpo_qwen3.trainer import response_logps
        from grpo_qwen3.config import GRPOConfig
        from types import SimpleNamespace

        class FakeModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.arange(15, dtype=torch.float32).reshape(3,5))
            def forward(self, input_ids, attention_mask, use_cache, logits_to_keep):
                self.keep = logits_to_keep
                return SimpleNamespace(logits=self.weight[input_ids][:,-logits_to_keep:])
        model = FakeModel()
        cfg = GRPOConfig(train_temperature=0.7, dtype="float32", autocast=False)
        actual = response_logps(model, [0,1], [2,0], cfg, torch.float32)
        expected = (model.weight[[1,2]] / 0.7).log_softmax(-1)[[0,1],[2,0]]
        torch.testing.assert_close(actual, expected)
        self.assertEqual(model.keep, 3)

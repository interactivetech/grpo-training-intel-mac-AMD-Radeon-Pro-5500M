# GRPO stability and throughput experiments (v2)

The original two-question run was a valuable hardware smoke test, not evidence
of reasoning improvement. The changes below preserve full-parameter training
on AMD/MPS and make the next experiments more controlled. The initial local results are preserved in
[LOCAL_VALIDATION_REPORT.md](../LOCAL_VALIDATION_REPORT.md); corrected matched
rollouts have since been validated locally. See the
[rounds 1–3 retrospective](../PROJECT_RETROSPECTIVE.md) and
[round 4 experiment plan](round4_plan.md) for the current findings and next steps.

## Follow-up after local validation

The first local v2 smoke run exposed a Transformers 4.57.1 default-merging
issue: Qwen3's temperature 0.6 and top-p 0.95 could be restored even with an
explicit fresh generation config, changing the sampler after the behavior
log-prob recorder. Matched rollouts now explicitly disable model-default
merging and neutralize the built-in sampling warpers. A CPU integration test
runs real generation with a tiny randomly initialized Qwen3, compares recorded
log-probs with the final sampling distribution and teacher-forced scoring,
and checks that no vocabulary entries are filtered.

The MPS verifier also previously compared a temperature-scaled training loss
to an unscaled post-update loss. It now uses the same trainer scorer, eval mode
and fixed response both before and after the step. The historical top-k/top-p
sampling in that hardware test is explicitly legacy (not a matched GRPO
test); the actual training-mode backward loss is logged separately.

Keep the earlier local-validation artifacts for comparison, but **start fresh
from the base model** for corrected matched rollouts; do not resume the old
smoke checkpoint. Use separate directories and keep the seed, LR, prompt
subset and batch size fixed to compare FP32 and FP16:

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python run.py verify
.venv/bin/python run.py train --config configs/stability_smoke.json --output-dir runs/v2_fixed_fp32_b1 --dtype float32 --generation-batch-size 1 --lr 1e-6
.venv/bin/python run.py train --config configs/stability_smoke.json --output-dir runs/v2_fixed_fp16_b1 --dtype float16 --loss-scale 128 --generation-batch-size 1 --lr 1e-6
```

If FP32 runs out of memory, record the failure and continue with FP16. Check
that the model-default override warning is absent during **matched rollout
generation** (unrelated legacy/greedy generation may emit other warnings).
Compare logged rollout log-prob MAE and clip fraction, nonzero optimizer
updates, rewards, EOS/truncation, timings and peak observed memory. A zero-signal
smoke run is not evidence that optimizer learning works; extend the smoke
only if needed to observe a nonzero group. These tests do not establish an
accuracy improvement.

## 1. Offline regrade and tests

From the repo root, using the existing Python 3.12 environment:

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python run.py regrade --predictions runs/baseline_eval/predictions.jsonl --output-dir runs/regraded_v2_baseline
.venv/bin/python run.py regrade --predictions runs/trained_eval/predictions.jsonl --output-dir runs/regraded_v2_trained
```

Regrade requires only the standard library. It does not modify the original
predictions. Historical numbers were reproduced using `legacy_final_numeric`.

| Saved predictions | Legacy correct | New conservative parser correct | No parsed answer | Repeated hash markers |
|---|---:|---:|---:|---:|
| Base | 761/1319 | 762/1319 (57.77%) | 16 | 21 |
| Step 2 | 742/1319 | 755/1319 (57.24%) | 47 | 858 |

The new parser is a deterministic heuristic, not a semantic math verifier.
It accepts explicit scalar answers, simple end-of-equation results,
percentages (GSM8K's scalar convention) and narrowly recognized contextual
quantities, and abstains on ambiguous terminal claims. It can still misgrade
unusual reasoning; manually inspect disagreements. This full regrade is
different from a partial manual correction of selected false negatives.
It recovers 17 previously incorrect trained outputs but rejects/changes 4
previously correct ones. The model still shows a major format/repetition shift.
Numerical correctness, canonical terminal `#### <number>` formatting,
EOS/truncation, and shaped reward are logged separately. The optional
`format_bonus` applies only to mathematically correct canonical answers.

## 2. Verify local hardware before training

```bash
.venv/bin/python run.py verify
.venv/bin/python run.py diagnose --device cpu --dtype float32 --output-dir runs/diag_cpu --steps 4
.venv/bin/python run.py diagnose --device mps --dtype bfloat16 --output-dir runs/diag_bf16 --reference-dir runs/diag_cpu --steps 4
.venv/bin/python run.py diagnose --device mps --dtype float16 --loss-scale 128 --output-dir runs/diag_fp16 --reference-dir runs/diag_cpu --steps 4
.venv/bin/python run.py diagnose --device mps --dtype float32 --output-dir runs/diag_fp32 --reference-dir runs/diag_cpu --steps 4
PYTORCH_MPS_AMD_GEMM=0 .venv/bin/python run.py diagnose --device mps --dtype bfloat16 --output-dir runs/diag_bf16_no_custom_gemm --reference-dir runs/diag_cpu --steps 4
```

The diagnostic fixes one prompt and known short response, including EOS. It
compares the first step's per-parameter gradient cosine/error and effective
policy update to CPU FP32, then tracks loss, changed-weight fraction, update
L2, fixed-prefix KL and EOS probability/rank across repeated steps. The CPU
reference saves ~4.8 GB of first-step gradients/updates, in addition to RAM
needed for CPU optimizer buffers. Use a different output directory for each
run; reference arguments (LR and token sequence) must match. This is a
teacher-forced precision diagnostic, not a substitute for stochastic GRPO
or an EOS generation test. FP32 MPS may exceed available VRAM; start with
the short response and stop if memory fails. The FP16 path uses a fixed,
explicit loss scale and aborts on nonfinite gradients; it does not silently
skip overflows or implement dynamic loss scaling. Keep reduced-precision
matmul accumulation disabled. The GEMM override is a diagnostic for the
community wheel, not for upstream standard PyTorch.

## 3. Smoke test and larger run

```bash
.venv/bin/python run.py train --config configs/stability_smoke.json --output-dir runs/v2_smoke_local
.venv/bin/python run.py train --config configs/stability_v2.json --output-dir runs/v2_bf16 --generation-batch-size 2
```

The smoke config uses three questions, four completions each, and eight
completions per accumulation window, exercising the final partial window
(assuming there is nonzero reward signal). The larger config uses 128 random
training questions, 128 reserved validation questions, eight prompts/update,
four completions per prompt, 512 response-token cap, Dr. GRPO, mean-centered
advantages, LR 3e-6, full-support rollout sampling, 0.01 KL, and a CPU FP32
reference model to avoid an extra resident GPU policy. CPU reference inference
can be slow and increase RAM consumption; try `reference_device: "mps"` only
after measuring VRAM headroom, or `kl_coef: 0` as a controlled ablation.

Generation starts at batch size 2 (score/backward still microbatch 1). Compare
batch sizes 1, 2, and 4 on identical settings; changing generation batch size
changes the RNG stream (batch seeds are logged), so don't compare exact sampled
completions across batch sizes. If driver memory or generation fails, reduce
batch size or maximum completion length. Driver memory is sampled at phase
boundaries, **not a guaranteed transient peak**. The code aborts on observed
driver allocation beyond the recommended limit.

```bash
# Optional precision/accumulation ablations (new output directories)
.venv/bin/python run.py train --config configs/stability_v2.json --output-dir runs/v2_fp16 --dtype float16 --loss-scale 128
.venv/bin/python run.py train --config configs/stability_v2.json --output-dir runs/v2_fp32acc --gradient-accumulation-dtype float32_cpu
.venv/bin/python run.py train --config configs/stability_v2.json --output-dir runs/v2_low_lr --lr 1e-6
```

CPU FP32 accumulation offloads each microbatch gradient, improving accumulation
precision and reducing resident GPU gradient buffers at the cost of additional
PCIe traffic and ~2.4 GB CPU gradient memory. The FP32 CPU master/moments remain.
The optimizer supports CPU-side policy casting, configurable chunk size and
CPU thread count, and optional per-update diagnostics. The FP32 master remains
the source of truth. Stochastic weight rounding and LoRA are intentionally
not enabled/implemented: establish a precision reference before comparing
these separate research experiments.

### Objective and rollout details

- `train_sampling_policy: "matched"` requires full support (top-k 0, top-p 1,
  min-p 0 and no repetition penalty). A custom logits processor applies the
  temperature and records **selected behavior token log-probs**, retaining
  only one vocabulary score tensor at a time. Scoring uses the same temperature,
  and logs cached-decode vs teacher-forced log-prob error and clip fraction.
  The frozen reference's response log-probs are recorded before the policy
  graph is built.
- `loss_type`: `grpo` divides by completion length, `dr_grpo` divides by
  max completion length, `dapo` uses global active-token normalization.
  Equal-reward samples are retained in the normalization; masked truncated
  samples are excluded from both advantages and denominator. Partial windows
  flush at epoch end using the actual active denominator.
- `policy_iterations: 1` is recommended initially; raise it only for an
  explicit clipped-rollout reuse experiment. Stored behavior probabilities
  and reference scores remain frozen across iterations. Checkpoint only after
  the rollout window, never mid-reuse. A max-step limit may stop further reuse
  in that window; resuming continues with fresh rollouts, not omitted reuse
  iterations. Compare the logged first-iteration and reuse events.
- `configs/short.json` and `configs/verified.json` opt into legacy sampling
  and legacy parser for historical reproduction; legacy mode intentionally
  retains rollout/scoring mismatch. They are not recommended for new learning
  experiments. `configs/full.json` now adopts full-support sampling, larger
  accumulation, Dr. GRPO, smaller LR and a validation reservation. The v2
  config is the recommended starting point. Historical JSON/log artifacts
  are unchanged.

## 4. Evaluation

Use the validation set for development, and the official test split only
for the final comparison. Keep decoding settings identical between base and
trained checkpoint. Compare greedy accuracy and multiple sampled seeds.

```bash
# Same greedy validation subset for baseline and trained policy.
.venv/bin/python run.py evaluate --config configs/stability_v2.json --output-dir runs/v2_base_val --greedy
.venv/bin/python run.py evaluate --config configs/stability_v2.json --model-path runs/v2_bf16/checkpoints/step_000016 --output-dir runs/v2_trained_val --greedy
# Use the actual final_checkpoint_path / step reported in summary.json.
# Reserve multiple seeded samples for final evaluation:
.venv/bin/python run.py evaluate --config configs/baseline.json --seeds 12345 12346 12347 --output-dir runs/v2_base_test
.venv/bin/python run.py evaluate --config configs/baseline.json --seeds 12345 12346 12347 --model-path /path/to/final/checkpoint --output-dir runs/v2_trained_test
```

Per-seed logs and aggregate mean/std are written separately; greedy runs use
one seed. If evaluating FP16/FP32, pass `--dtype` to both baseline and trained
commands. Test full-split evaluation remains the default for baseline config.
A fixed seed does not remove sampling variance. Full tests take hours on this
hardware; never infer improvement from the first smoke checkpoint.

Full resumable checkpoints now default to every 10 optimizer steps in v2.
Model-only snapshots default to every 5; they cannot resume optimizer state.
Retention applies separately to full and light snapshots. For a new run use
a new output directory. Resume from a full checkpoint with a matching training
config and `--resume-from`, optionally a new output directory or LR/epoch limit.

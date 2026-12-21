# Local Validation Report — Round 2 (post-fix re-validation)

Date: 2026-12-21 (America/New_York) · Host: Intel MacBook Pro (physical)
Branch: `grpo-stability-v2` pulled with `git pull --ff-only origin grpo-stability-v2`
HEAD: `490b8a98ea43cbc64ada3f5c26528155f785ffde` — "Fix matched Qwen3 sampling and
MPS verification objective" (confirmed present; fast-forward from `b8cfc35`).
Round-1 report: [LOCAL_VALIDATION_REPORT.md](LOCAL_VALIDATION_REPORT.md) (commit `b8cfc35`).

## 0. What changed in 490b8a9

- `grpo_qwen3/rollout.py`: new `matched_generation_kwargs()` — matched rollouts now
  pass `use_model_defaults: False`, an explicit full-support `GenerationConfig`
  (temperature 1.0, top_k 0, top_p 1.0) and the behavior-log-prob recorder, so
  Transformers 4.57.1 can no longer re-merge Qwen3 model-specific defaults
  (temp 0.6 / top_p 0.95 / repetition penalty) *after* the recorder.
- `verify_mps.py`: before/after losses are now measured with the **same** trainer
  scorer (`verification_objective` → `response_logps`, eval mode, no grad); the
  hardware teaching test is explicitly `train_sampling_policy = "legacy"` and now
  calls `validate_config`; the training-mode backward loss is logged separately.
- `tests/test_torch.py`: new `test_matched_generation_ignores_model_sampling_defaults`
  (real `generate()` on a tiny randomly-initialized Qwen3 whose generation_config
  deliberately conflicts; asserts recorded log-probs equal the final sampling
  distribution and teacher-forced scoring, and that no vocab entries are filtered).
- `docs/stability_v2.md`: follow-up section documenting the fix and the fresh
  smoke-test commands (start from the base model, no resume).

## 1. Unit tests

Command: `.venv/bin/python -m unittest discover -s tests -v`
Log: `runs/local_validation_logs/unittest_round2.log`

**15/15 passed in 12.820 s. 0 failures, 0 errors, 0 skips** (round 1: 14/14).
The new test `test_matched_generation_ignores_model_sampling_defaults` passed,
which is the direct automated confirmation that model-specific sampling defaults
no longer override matched generation.

## 2. GPU verification (`run.py verify`) — now PASSES

Log: `runs/local_validation_logs/verify_round2.log`; results JSON:
`verify_mps_results.json` (the pre-round-2 main-branch copy is preserved at
`runs/local_validation_logs/verify_mps_results_pre_round2_mainbranch.json`).

`all_checks_passed: true`. The previously failing objective-decrease assertion
now compares like with like:

| Quantity | Value |
|---|---:|
| Loss before update (same scorer, eval mode) | **0.15166515** |
| Loss after update (same scorer) | **0.14820749** |
| Loss decrease | **+0.0034577** (assertion `> 0` satisfied) |
| Training-mode backward loss (logged separately) | 0.15201151 (equals the historical main-branch value) |
| grad_norm raw / clipped / clip_coef | 3.8942 / 1.0 / 0.2568 |
| Changed params / quantized elements | 247 / 7,167,090 |
| Policy == quantized FP32 master (start & end) | true |
| Peak GPU driver | 3,499 MB (42.8% of the 8,176 MB limit) |

All earlier stages (synthetic inference/backprop parity, AdamW parity, MLP
training, Qwen3 CPU-vs-MPS parity, MPS generation, reward unit tests) passed as
in round 1. The single remaining transformers "generation flags may be ignored"
warning in the verify log comes from the *intentionally legacy* hardware teaching
test, not from the matched training path.

## 3. Model-specific sampling defaults no longer override matched generation

Confirmed by three independent lines of evidence:

1. **Code**: `matched_generation_kwargs` sets `use_model_defaults: False` and an
   explicit full-support `GenerationConfig`; HF's built-in sampling warpers are
   neutralized (temperature applied once inside the recorder).
2. **Automated test**: `test_matched_generation_ignores_model_sampling_defaults`
   passes (conflicting model defaults temp 0.6 / top_p 0.95 / top_k 7 /
   repetition_penalty 1.1; scores equal `raw / temp`; recorded log-probs equal
   the final sampling distribution and `response_logps`; no vocab filtering).
3. **Runtime**: round-2 smoke logs contain **zero** "generation_config default
   values have been modified" / "flags may be ignored" warnings (round-1 smoke
   log contains one). Consequence visible in the metrics: recorded rollout
   log-prob MAE collapses to ~2–3e-6 nats (FP32) and 0.0034 (FP16), versus
   0.0128–0.0217 in round 1, and the PPO clip fraction is exactly 0.0 (the
   behavior ratio is now exactly 1 at policy iteration 1).

## 4. Controlled smoke runs (base model, no resume)

Both started from `Qwen/Qwen3-0.6B` (no `--resume-from`), fresh output dirs,
`configs/stability_smoke.json` with overrides, generation batch size 1,
LR 1e-6. Sequential, not concurrent. Both exited 0 — **FP32 did not run out of
memory** at batch 1 (peak 7,485 MB = 91.5% of the recommended 8,176 MB limit;
within limit but with little headroom — see §7).

### 4.1 FP32, generation batch 1 (`runs/v2_fixed_fp32_b1`)

- Optimizer steps: 2 updates, 0 skipped; 12 completions (3 questions × 4).
- Per-step: loss +0.027271 / −0.011230; window mean reward 0.525 / 0.750.
- Rewards: sum 7.2, 7/12 correct (0.583).
- rollout log-prob MAE: 3.12e-06 / 2.07e-06 nats; clip fraction 0.0 / 0.0.
- Grad norms raw: 3.1146 / 2.6686 (clipped to 1.0; coef 0.3211 / 0.3747);
  310/310 params with grad; finite.
- Changed parameters (update diagnostics): step 1 504,879,961 elements
  (84.7%), master update L2 0.020896, quantized update L2 0.020896 (identical —
  FP32 policy loses nothing); step 2 493,232,625 (82.8%), L2 0.014798 / 0.014798.
- EOS/truncation: 12/12 EOS-terminated, 0 truncated, 0 masked; 11 `####`
  markers total, 2 canonical-format completions.
- Generation: 2,124 tokens in 172.5 s = **12.31 tok/s** (batch 1); scoring 15.6 s;
  optimizer 42.6 s; total run 266.9 s.
- Memory: peak driver 7,485.3 MB (91.5% of limit), peak current 4,812.4 MB;
  RAM used 55.7%, process RSS 9.23 GB. `within_vram_limit: true`;
  final policy == quantized master; weights finite.

### 4.2 FP16 ×128 loss scale, generation batch 1 (`runs/v2_fixed_fp16_b1`)

- Optimizer steps: **1 update + 1 correctly skipped zero-gradient window**;
  12 completions. The second window (question 3) produced four all-correct
  completions (mean reward 1.0) → equal rewards → zero advantages → zero
  gradient → update skipped by design (`skipped_zero_gradient_update: true`,
  `params_with_grad: 0`). This is the objective working as specified, not a
  failure; it does mean an all-correct window consumes rollouts without
  learning signal.
- Step 1: loss +0.027260; window mean reward 0.525; rollout log-prob MAE
  0.003361 nats; clip fraction 0.0; grad norm raw 3.2315 (coef 0.3095);
  310/310 params with grad; finite.
- Changed parameters: 57,057,837 elements (9.57%); master update L2 0.020892,
  quantized (policy) update L2 0.011314 → **54% of the FP32-magnitude update
  survives FP16 quantization**, versus the 1–3% weight-change / ~99.6% update
  error measured for BF16 in round-1 §6.
- Rewards: sum 8.2, 8/12 correct (0.667).
- EOS/truncation: 12/12 EOS-terminated, 0 truncated, 0 masked; 11 `####`
  markers, 2 canonical completions.
- Generation: 2,104 tokens in 136.4 s = **15.42 tok/s** (batch 1); scoring 11.5 s;
  optimizer 13.1 s; total run 192.3 s.
- Memory: peak driver 4,818.2 MB (58.9% of limit), peak current 2,479.8 MB;
  RAM used 57.2%, process RSS 9.15 GB. `within_vram_limit: true`;
  final policy == quantized master; weights finite; no overflow at loss scale
  128 (no nonfinite-gradient abort).

## 5. Comparison with round-1 local results

| Metric | Round 1: bf16, batch 2, LR 3e-6 | Round 2: FP32, batch 1, LR 1e-6 | Round 2: FP16×128, batch 1, LR 1e-6 |
|---|---:|---:|---:|
| Unit tests | 14/14 | 15/15 | 15/15 |
| `run.py verify` | FAILED (scorer mismatch) | PASS (+0.00346, same scorer) | PASS (same run) |
| Sampling-default override | present (1 warning; MAE 0.013–0.022) | gone (0 warnings; MAE 2–3e-6) | gone (0 warnings; MAE 0.0034) |
| Optimizer updates / skipped | 2 / 0 | 2 / 0 | 1 / 1 (all-correct window, by design) |
| Window losses | −0.0104 / +0.0157 | +0.0273 / −0.0112 | +0.0273 |
| Clip fraction | 0.0079 / 0.0051 | 0.0 / 0.0 | 0.0 |
| Grad norms raw | 1.61 / 2.60 | 3.11 / 2.67 | 3.23 |
| Changed-weight fraction | n/a (not logged) | 84.7% / 82.8% | 9.6% |
| Quantized-vs-master update L2 | n/a | identical (FP32) | 0.0113 vs 0.0209 (54%) |
| Rewards (sum, correct) | 8.1, 8/12 | 7.2, 7/12 | 8.2, 8/12 |
| EOS found / truncated / masked | 11 / 1 / 1 | 12 / 0 / 0 | 12 / 0 / 0 |
| `####` markers / canonical | 11 / 1 | 11 / 2 | 11 / 2 |
| Generation throughput | 16.60 tok/s (batch 2) | 12.31 tok/s (batch 1) | 15.42 tok/s (batch 1) |
| Peak GPU driver | 5,149 MB (63%) | **7,485 MB (91.5%)** | 4,818 MB (59%) |
| Peak RAM / RSS | 56.0% / 10.03 GB | 55.7% / 9.23 GB | 57.2% / 9.15 GB |
| Total run time | 247.9 s | 266.9 s | 192.3 s |

Differences vs round 1 are explained by the intentional changes, not by
regression: matched sampling now records exact behavior log-probs (MAE → ~0,
clip fraction → 0); batch-1 generation is slower per token than batch-2 but
unaffected by the default-merge bug; FP32 policy weights change ~8× more per
step than FP16 and ~30× more than BF16 (round-1 §6), consistent with the
round-1 diagnose predictions. Reward/correct counts differ only because the
sampling RNG stream changed (different dtype/batch/LR); both remain ~0.6 correct
rate on 3 questions, i.e. base-model level — as expected for a mechanics smoke
test.

## 6. Errors

None. All four pipeline steps exited 0 (`runs/local_validation_logs/round2_status.txt`).
No OOM (FP32 peaked at 91.5% of the VRAM limit but stayed under), no fp16
overflow at loss scale 128, no unsupported operations, no assertion failures.

## 7. Observations and recommended next steps

1. **FP32 VRAM headroom is thin**: 7,485 MB of 8,176 MB at generation batch 1.
   Any increase (batch >1 rollouts, longer completions, or a resident reference
   model) will likely exceed the limit. Keep FP32 for diagnostics/references or
   batch-1 confirmations only.
2. **FP16×128 remains the recommended training dtype**: it preserves 54% of the
   master-magnitude update (9.6% of weights change per step) with 59% VRAM and
   no overflows, while BF16 preserved ~1–3% (round-1 §6). The round-2 FP16 run
   also produced 12/12 EOS-terminated completions and 2 canonical answers.
3. **All-correct windows yield zero signal**: the FP16 run's second window was
   correctly skipped (equal rewards → zero advantages). With group_size 4 this
   is common early on. Options to consider for the next experiment: larger
   groups, advantage normalization on (the smoke config sets
   `advantage_normalize: false`), or accepting skipped windows as designed
   behavior — but do not "fix" it by adding signal where rewards are equal.
4. **Keep the round-1 artifacts for comparison** (they are committed at
   `b8cfc35`); this round's lightweight artifacts are committed alongside.
   Model weights and optimizer checkpoints under
   `runs/v2_fixed_*_b1/checkpoints/` remain local per `.gitignore`.
5. Re-run `run.py diagnose --device mps --dtype float16 --loss-scale 128
   --reference-dir runs/diag_cpu` after any torch/driver change; the round-1
   parity numbers remain the baseline.

## 8. Artifact paths

| Artifact | Path |
|---|---|
| This report | `LOCAL_VALIDATION_REPORT_ROUND2.md` |
| Pipeline status / orchestrator | `runs/local_validation_logs/round2_status.txt`, `runs/local_validation_logs/run_round2.sh` |
| Unit test log | `runs/local_validation_logs/unittest_round2.log` |
| Verify log / results | `runs/local_validation_logs/verify_round2.log`, `verify_mps_results.json` |
| Pre-round-2 verify results (preserved) | `runs/local_validation_logs/verify_mps_results_pre_round2_mainbranch.json` |
| Smoke logs | `runs/local_validation_logs/smoke_v2_fixed_fp32_b1.log`, `smoke_v2_fixed_fp16_b1.log` |
| Machine-readable extract | `runs/local_validation_logs/round2_metrics_extract.json` |
| FP32 run outputs | `runs/v2_fixed_fp32_b1/{summary.json,metrics.jsonl,training_samples.jsonl}` |
| FP16 run outputs | `runs/v2_fixed_fp16_b1/{summary.json,metrics.jsonl,training_samples.jsonl}` |
| Round-1 report + artifacts | `LOCAL_VALIDATION_REPORT.md`, `runs/local_validation_logs/`, `runs/diag_*`, `runs/v2_smoke_local/`, `graphs/` |
# Local Validation Report — GRPO stability v2 (grpo-stability-v2)

Date: 2026-12-20 (America/New_York) · Host: Intel MacBook Pro (physical)
Repo: `/Users/mendeza/121724-dsh-env-test/grpo-qwen3` (remote: https://github.com/interactivetech/grpo-training-intel-mac-AMD-Radeon-Pro-5500M)

## 1. Hardware and software environment

| Item | Value |
|---|---|
| macOS | 15.7.4 (build 24G517) |
| CPU | Intel Core i9-9880H @ 2.30 GHz, 8 cores / 16 threads |
| Discrete GPU | AMD Radeon Pro 5500M, 8 GB VRAM (PCIe), Metal 3 |
| Integrated GPU | Intel UHD Graphics 630 (not used) |
| MPS recommended max working set | 8,573,157,376 B (8,176 MB ≈ 7.98 GiB); MPS core count 24 |
| System RAM | 32 GB (34,359,738,368 B) |
| Disk (APFS data volume) | 1.8 TiB total; ~7.5 GiB free at session start, ~56 GiB free later in session (purgeable space reclaimed by the OS); ~47 GiB free during precision experiments |
| Python | 3.12.1 (`.venv`) |
| PyTorch | 2.15.0 — custom `torch-mps-amd` build (USE_MPS=1, no CUDA; COMMIT_SHA=31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457, Accelerate BLAS) |
| Transformers | 4.57.1 (torchvision 0.29.2) |
| MPS availability | `torch.backends.mps.is_available() == True`, `is_built() == True` |
| Reduced-precision matmul accumulation | **Disabled**: `torch.backends.mps.matmul.allow_fp16_accumulation == False` (enforced by trainer/evaluator/diagnostics/verify code paths) |
| MPS dtype support | bfloat16 and float16 both allocate/compute correctly in this build |

Notes:
- The custom build exposes snake-case MPS memory APIs (`recommended_max_memory`, `current_allocated_memory`, `driver_allocated_memory`); the upstream camelCase names are absent. All repo code uses the supported names.
- No `PYTORCH_MPS_AMD_*` environment variables were set in the shell prior to the experiments (the GEMM override is set explicitly for experiment 5 only).

## 2. Git branch and commit

- Checked out branch: `grpo-stability-v2` (fetched from `refs/pull/1/head`; identical to `origin/grpo-stability-v2`).
- Commit SHA: `e99f790547178bfe7de9f3c32aace6e1d2151eb2` ("Improve GRPO reward correctness, rollout alignment, stability and local diagnostics").
- Base: `6633657` (= `origin/main`, "Initial commit").
- Working tree was clean before switching; no uncommitted changes existed or were discarded.
- PR scope: 21 files, +1461/−235 (reward parser, Dr. GRPO objective, matched full-support sampling policy, offloaded-AdamW diagnostics, CPU/MPS precision diagnostics, regrade tool, smoke/stability configs, new tests).

## 3. Regression test results

Command: `.venv/bin/python -m unittest discover -s tests -v`
Log: `runs/local_validation_logs/unittest_v2.log`

**Result: 14/14 tests passed in 12.347 s. 0 failures, 0 errors, 0 skips.**

The remote review environment passed 10 tests and skipped 4 PyTorch-dependent
tests (`test_torch.py` skips when torch/transformers are missing). On this Mac
torch 2.15.0 and transformers 4.57.1 are present, so **all 14 tests executed
and passed**, including the previously skipped ones:

- `test_actually_sampled_logps` — recorded decode log-probs equal teacher-forced log-probs
- `test_clipped_surrogate` — clipped GRPO surrogate gradient
- `test_optimizer_matches_fp32_adamw` — OffloadedAdamW matches `torch.optim.AdamW` exactly (incl. zero-grad skip semantics)
- `test_response_alignment` — response token/logit alignment

No test was skipped or failed; nothing to report per test.

## 4. Historical regrading results

Commands (per PR instructions) and logs:
`runs/local_validation_logs/regrade_baseline.log`, `runs/local_validation_logs/regrade_trained.log`
Outputs: `runs/regraded_v2_baseline/`, `runs/regraded_v2_trained/`

| Set | Correct (new parser) | Legacy correct | Gained | Lost | No parsed answer | Repeated `####` markers | Canonical format |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline (1319) | **762** (57.77%) | 761 | 1 | 0 | 16 | 21 | 113 (69 correct) |
| Trained step 2 (1319) | **755** (57.24%) | 742 | 17 | 4 | 47 | 858 | 0 (0 correct) |

**Reproducible: yes.** Both match the remote analysis exactly (baseline 762/1319,
trained 755/1319), including the doc's "+17 recovered / −4 rejected" trained
breakdown and the repeated-marker counts (21 vs 858) that document the
trained model's format/repetition degradation. Original prediction files were
not modified (offline regrade writes only to the new output dirs).

## 5. GPU verification (`run.py verify`)

Log: `runs/local_validation_logs/verify_v2.log` · Debug replica:
`runs/local_validation_logs/verify_stage6_debug.py` / `.log`

All stages passed **except the final Qwen3 objective-decrease assertion**, which
failed with `loss_decrease = -0.027865856885910034`:

| Stage | Result | Key numbers |
|---|---|---|
| Environment probe | PASS | torch 2.15.0, MPS true, recommended max 8,573,157,376 B, `allow_fp16_accumulation=False` |
| Synthetic inference parity (CPU vs MPS bf16) | PASS | max abs diff 0.00195 (≤ bf16 rounding 0.0039), top-1 agreement 32/32 rows |
| Synthetic backprop parity | PASS | grad max abs diff 0.0 for both weight and input grads; finite, nonzero |
| OffloadedAdamW formula parity | PASS | master/exp_avg/exp_avg_sq max diff 0.0 vs CPU AdamW; bf16 policy == quantized master |
| Synthetic MLP training (5 steps) | PASS | loss 0.8672 → 0.8125, grads finite |
| Qwen3-0.6B inference parity CPU vs MPS | PASS | logits cosine 0.99959, top-1 identical (token 17), top-5 overlap 4/5 |
| Qwen3 MPS generation | PASS | "2 + 2 = 4\n\n#### 4", 1.87 tok/s, EOS-terminated |
| Reward rule unit tests | PASS | 7/7 cases |
| Qwen3 gradient-checkpointing backward + OffloadedAdamW update | **ASSERTION FAILED** (see below) | grad_norm 4.71, clip_coef 0.212, 247/310 params changed, 7,157,134 elements changed; policy==master after update; driver 3.66 GB ≤ 8.18 GB limit |

### Root cause of the verify failure (confirmed, with measurements)

The failure is a **measurement-convention mismatch introduced by the PR**, not a
math/optimizer/GPU fault:

1. The PR changed `GRPOConfig` defaults: `train_sampling_policy` now defaults to
   `"matched"`, under which `response_logps`/`_score_completion` divide logits by
   `train_temperature` before computing log-probs (matched behavior/scoring semantics).
2. `verify_mps.py` (unchanged by the PR) still sets `train_temperature = 0.7` but
   never sets `train_sampling_policy`, so `loss_unscaled_before_update` is now
   computed with **temperature-scaled** logits (0.11892), while the post-update
   loss is recomputed **inline with raw logits** (0.14679). The assertion compares
   these two incomparable quantities: 0.11892 − 0.14679 = **−0.02787** → fail.
3. Under a consistent convention the objective **does decrease**:
   - temperature-scaled before/after: 0.11892 → 0.11305, decrease **+0.00587**
   - raw before/after (using the old main-branch raw measurement 0.15201 for
     "before", same completion): 0.15201 → 0.14679, decrease ≈ **+0.0052**
   - The previous main-branch verify run (stale `verify_mps_results.json`,
     commit 6633657) measured +0.00532 on the same 100-token completion — the
     new-run behavior is consistent with it.
4. Supporting evidence the completion/reward path is unchanged: same 100-token
   response, same extracted answer (72), reward 1.0 under both the new and the
   legacy parser, same 247 changed params; grad norm changed (3.895 → 4.713)
   because gradients now flow through temperature-scaled logits, which is the
   intended matched-scoring semantics.
5. Secondary observation: `verify_mps.py` sets `top_p=0.8, top_k=20`, which
   violates the PR's own `matched`-policy requirement of full-support sampling
   (`validate_config` would reject it); verify never calls `validate_config`, so
   this inconsistency is silent. It does not affect the assertion outcome
   (temperature is what matters here) but shows verify is out of sync with the
   PR's config contract.

Suggested PR fix (not applied here): either set `cfg.train_sampling_policy =
"legacy"` in `verify_mps.py` to restore historical scoring semantics, or compute
the post-update loss with the same scorer (`response_logps`) so both sides of
the subtraction share one convention.

Also note: the crashed run exited before writing `verify_mps_results.json`, so
the file at the repo root still contains the **old main-branch** results (dated
Dec 20, commit 6633657). It was not overwritten. Do not confuse it with this
run's output; this run's full log is `runs/local_validation_logs/verify_v2.log`.

Minor measured observation: two before-update scoring passes of the same
completion (gradient-enabled train-mode vs no-grad eval-mode) differed by
≤0.00065 in mean log-prob (0.11892 vs 0.11827); repeated no-grad passes were
bit-identical (max abs diff 0.0). This pass-to-pass variation is ~40× smaller
than the failing assertion's margin and does not affect the conclusion.

## 6. Precision experiments (diagnose)

All five experiments ran sequentially (never concurrently), each with a
pre-run disk/RAM check recorded in `runs/local_validation_logs/run_precision_experiments.sh`
output. **All five completed with exit code 0 — no OOM, no unsupported
operations, no fp16 overflow aborts.** Status file:
`runs/local_validation_logs/experiment_status.txt`.

Design (per `docs/stability_v2.md`): fixed prompt (GSM8K train row 0, GT=72),
fixed short response `#### 72` + EOS (≤64 tokens), 4 optimizer steps at
LR 1e-6 with grad_clip 1.0. The CPU FP32 run stores first-step per-parameter
gradients/updates under `runs/diag_cpu/first_step/` (310 tensors each;
measured 4.4 GB on disk, matching the doc's ~4.8 GB estimate); MPS runs
compare against them and store only metrics.

### 6.1 First-step gradient/update parity vs CPU FP32 reference

Aggregate = norm-weighted across all 310 parameter tensors (reference total
grad L2 = 934.80, update L2 = 0.0207):

| Run | Grad cosine (min / mean) | Grad rel-L2 (agg / max / mean) | Update rel-L2 (agg / max) | Update cosine (min) |
|---|---|---|---|---|
| MPS FP32 | 1.000000 / 1.000223 | **2.3e-05** / 1.05e-04 / 2.5e-05 | **0.00043** / 0.0079 | 0.9988 |
| MPS FP16 (loss_scale 128) | 0.999737 / 1.000190 | **0.0079** / 0.0245 / 0.0086 | 0.962 / 1.010 | 0.0313 |
| MPS BF16 (custom GEMM) | 0.993298 / 0.998846 | **0.0628** / 0.1354 / 0.0639 | 0.996 / 1.011 | 0.0038 |
| MPS BF16 (PYTORCH_MPS_AMD_GEMM=0) | 0.987389 / 0.999031 | **0.0551** / 0.1625 / 0.0541 | 0.996 / 1.001 | 0.0003 |

(Cosine means slightly above 1.0 are float rounding in the similarity formula.)

Reading: FP32-on-MPS reproduces the CPU reference to float32 rounding. FP16
gradients are ~8× more accurate than BF16 gradients (0.79% vs 6.3% aggregate
relative L2). In both reduced precisions the *effective policy update* is
~96–99% different from the FP32 update in element-wise L2 — because Adam's
~1e-6 per-weight step falls below the policy dtype's resolution for most
weights and is rounded away when the FP32 master is cast back to the policy
dtype (see 6.2).

### 6.2 Per-step dynamics (4 steps, LR 1e-6)

| Step | Metric | CPU FP32 | MPS BF16 | MPS FP16 | MPS FP32 | MPS BF16 no-GEMM |
|---|---|---:|---:|---:|---:|---:|
| 1 | loss_before | 6.943 | 6.926 | 6.929 | 6.943 | 6.917 |
| 2 | loss_before | 3.464 | 6.752 | 5.500 | 3.464 | 6.756 |
| 3 | loss_before | 1.353 | 6.070 | 3.503 | 1.353 | 6.191 |
| 4 | loss_before | 0.720 | 5.910 | 3.152 | 0.720 | 6.007 |
| 1–4 | changed weight fraction | 0.771 / 0.779 / 0.774 / 0.781 | **0.012 / 0.017 / 0.012 / 0.026** | 0.094 / 0.117 / 0.074 / 0.101 | 0.771 / 0.779 / 0.774 / 0.781 | 0.012 / 0.017 / 0.012 / 0.026 |
| 1–4 | KL from initial policy | 3.797 / 5.923 / 6.602 / 7.167 | **0.0005 / 0.0045 / 0.0052 / 0.166** | 0.005 / 3.326 / 3.902 / 6.793 | 3.797 / 5.923 / 6.602 / 7.166 | 0.003 / 0.004 / 0.002 / 0.207 |
| 1–4 | EOS probability | 0.963 / 0.990 / 0.994 / 0.997 | **0.00014 / 0.00031 / 0.00070 / 0.133** | 0.002 / 0.942 / 0.964 / 0.994 | 0.963 / 0.990 / 0.994 / 0.997 | 0.00018 / 0.00055 / 0.00062 / 0.165 |
| 1–4 | EOS rank | 1 / 1 / 1 / 1 | 12 / 10 / 7 / 2 | 6 / 1 / 1 / 1 | 1 / 1 / 1 / 1 | 12 / 8 / 8 / 2 |
| — | grad_norm (clip_coef) | 935→58 (0.0011→0.017) | 972→1088 (~0.001) | 938→230 (0.0011→0.0044) | 935→58 (0.0011→0.017) | 963→1076 (~0.001) |
| — | master update L2 (step 1) | 0.02069 | 0.02069 | 0.02069 | 0.02069 | 0.02069 |
| — | quantized update L2 (step 1) | 0.02069 | **0.0040** | 0.0111 | 0.02069 | 0.0040 |
| — | initial EOS probability | 0.0001225 | 0.0001732 | 0.0001272 | 0.0001225 | 0.0001128 |

Key measurements:

1. **BF16 policy update is largely destroyed by quantization.** The FP32 master
   update (L2 0.0207/step) is identical across runs, but only 0.0040 of it
   survives in the BF16 policy at step 1 (vs 0.0111 for FP16, 0.0207 for
   FP32). Only 1.2–2.6% of BF16 policy weights change per step (vs 77–78% in
   FP32), KL stays ≤0.17 after 4 steps, and the fixed-response loss barely
   moves (6.93 → 5.91 vs 6.94 → 0.72 on CPU). Mechanism: Adam's per-weight
   step (~LR = 1e-6) is below BF16's resolution (≈ |w|·2⁻⁸, e.g. ~1.6e-4 at
   |w|=0.02) for ~98% of weights, so those updates round to zero when the
   master is cast back to the policy.
2. **FP16 preserves far more of the update** (7–12% of weights change;
   quantized update L2 0.011–0.037) and tracks FP32 dynamics closely: loss
   6.93 → 3.15, KL 6.79 vs CPU 7.17 at step 4, and **EOS probability reaches
   0.942 (rank 1) by step 2**, 0.994 by step 4. No overflow occurred with the
   fixed loss scale 128 (gradients stayed finite; the diagnostic aborts on
   nonfinite gradients — it did not).
3. **FP32-on-MPS is bit-faithful to CPU FP32** (loss/KL/EOS identical to 4–6
   decimals; grad rel-L2 2.3e-05), confirming the GPU computes the expected
   mathematics — the deviations in reduced precision come from dtype
   representation, not from wrong kernels.
4. **BF16 forward noise is visible even at step 0**: initial EOS probability
   0.000173 (BF16) vs 0.0001225 (FP32) — ~40% relative difference on a tiny
   probability; FP16/FP32 agree with CPU within ~4%.
5. **`PYTORCH_MPS_AMD_GEMM=0` is not a no-op on this build**: results differ
   numerically (step-1 loss 6.917 vs 6.926, grad norms 963 vs 972, KL 0.0031
   vs 0.0005) and sampled driver memory is ~830 MB higher (4292 vs 3460 MB),
   while gradient parity is marginally better (5.5% vs 6.3% aggregate rel-L2).
   BF16 behavior is qualitatively unchanged — the quantization freeze dominates
   either kernel path.
6. Numerical stability: all runs finite throughout; master/policy consistency
   (`policy_matches_fp32_master_quantized`) True in every run and every step;
   gradients heavily clipped every step (raw norms 58–1097 vs clip 1.0), so
   updates are norm-limited rather than curvature-limited.

### 6.3 Execution time and memory (sampled MPS driver allocation)

| Run | Wall time (4 steps + load) | Sampled driver memory | % of 8,176 MB limit |
|---|---|---|---|
| diag_cpu (CPU FP32) | 4 m 38 s | n/a (CPU) | n/a |
| diag_bf16 | 3 m 15 s | 3,460 MB | 42.3% |
| diag_fp16 (×128 scale) | 3 m 35 s | 3,333 → 4,358 MB | 40.8 → 53.3% |
| diag_fp32 | 3 m 07 s | 5,421 MB | 66.3% |
| diag_bf16_no_custom_gemm | 3 m 23 s | 4,292 MB | 52.5% |

RAM stayed healthy (system memory free 71–79% in all prechecks). Disk: 4.4 GB
consumed by the CPU reference tensors; 47–52 GiB remained free throughout.

## 7. GRPO smoke test

Command: `.venv/bin/python run.py train --config configs/stability_smoke.json
--output-dir runs/v2_smoke_local` — **exit code 0**.
Log: `runs/local_validation_logs/smoke_v2_local.log`; artifacts under
`runs/v2_smoke_local/` (7.8 GB incl. checkpoint).

Run shape: 3 training questions × 4 completions (group_size 4), generation
batch size 2, accumulation window 8, BF16 policy + autocast, Dr. GRPO loss
(max-length denominator), LR 3e-6, KL coef 0, format_bonus 0.1, truncated
completions masked, seed 42.

| Checklist item | Result | Evidence |
|---|---|---|
| Batched rollout generation works | ✅ | 12 completions in 6 batches of ≤2; batch seeds derive correctly (`42 + row·1009 + batch_j`: 7055979/7055981 for row 6993, batches j=0,2); 1,950 generated tokens at 16.6 tok/s |
| Rollout log-probs align with teacher-forced scoring | ✅ | `rollout_logp_mae` = 0.0217 nats (step 1), 0.0128 (step 2); recorded `rollout_logps` length equals response token count for every completion |
| Rewards and group-relative advantages correct | ✅ | Group GT=5: rewards [1,1,0(masked),1] → active mean 1.0, all advantages 0 (equal rewards retained, zero signal); GT=44: [1.0, 0.0, **1.1**, 1.0] → mean 0.775, advantages [0.225, −0.775, 0.325, 0.225] (format bonus only on the canonical `#### 44`); GT=200: [1,0,1,0] → advantages [0.5, −0.5, 0.5, −0.5]. Masked truncated completion excluded from advantages and denominators |
| Gradients finite and nonzero when learning signal exists | ✅ | grad_norm_raw 1.607 / 2.597 (clipped to 1.0, coef 0.62 / 0.39); 310/310 params with grad; `gradient_finite: true`; `skipped_zero_gradient_update: false` both steps |
| Partial accumulation window flushed correctly | ✅ | Step 1 = full window (8 completions, 7 active, multiplier 8/7, 486 scored tokens); step 2 = final partial window (4 completions, all active, `pos == qlen` boundary, multiplier 8/4, 497 tokens) — flushed at epoch end with the actual active denominator |
| AdamW updates and checkpoint saving work | ✅ | 2 optimizer updates; `checkpoints/step_000002/` contains `model.safetensors` (310 BF16 tensors), `optimizer_state.pt` (FP32 master + exp_avg + exp_avg_sq, step_count=2, loads cleanly), `trainer_state.json` (optimizer_step=2, config snapshot, cumulative counters) — full resumable checkpoint |
| Policy weights match FP32 master cast to policy dtype | ✅ | `start_policy_master_consistency` and `final_policy_master_consistency`: `policy_matches_fp32_master_quantized: true`, master/policy finite |
| VRAM within recommended limit | ✅ | `within_vram_limit: true`; peak driver 5,149 MB = 63% of the 8,176 MB limit; peak current 2,436 MB |
| No severe EOS suppression or repetitive generation | ✅ | 11/12 completions EOS-terminated (the 1 truncated sample hit the 256-token cap mid-equation and was masked); completions are coherent step-by-step solutions; `####` marker counts 0–1 per completion (vs 858/1319 repeated markers in the historical trained eval) |

Generation batch size 1 was **not** needed: batching worked at size 2 with no
errors and rollout/scoring alignment within 0.02 nats.

**Caveat (per instructions):** this is a 3-question smoke run with 2 optimizer
steps on the *base* model. It validates mechanics only and is **not** evidence
of mathematical-reasoning improvement.

## 8. Runtime and memory measurements

| Phase | Time | Throughput | Memory |
|---|---|---|---|
| Verify: Qwen3 CPU BF16 forward (35 tok) | 4.51 s | — | CPU |
| Verify: model CPU→MPS move | 3.55 s | — | — |
| Verify: Qwen3 MPS BF16 forward | 6.68 s | — | 1,217 MB current / 1,262 MB driver |
| Verify: MPS generation (12 tok) | 6.43 s | 1.87 tok/s (batch 1) | 1,271 MB driver |
| Verify: full-param backward + AdamW (stage 6 replica) | backward+score ~7 s fwd; optimizer 28.4 s | — | 1,373 MB current / 3,659 MB driver |
| Precision experiments (4 steps each) | CPU 4 m 38 s; BF16 3 m 15 s; FP16 3 m 35 s; FP32 3 m 07 s; BF16-noGEMM 3 m 23 s | — | driver: BF16 3,460 MB; FP16 3,333→4,358 MB; FP32 5,421 MB; BF16-noGEMM 4,292 MB |
| Smoke: generation (12 completions, batch 2) | 117.5 s | 16.6 tok/s | — |
| Smoke: scoring/backward (12 completions, microbatch 1) | 19.8 s | 49.6 tok/s | — |
| Smoke: 2 optimizer updates | 68.4 s (27.5 + 40.9) | 0.029 updates/s | — |
| Smoke: final checkpoint save | 42.3 s | — | — |
| Smoke: total run | **247.9 s** | 9.5 train-tok/s | peak driver **5,149 MB (63%)**; peak current 2,436 MB; peak system RAM used 19.2 GB (56%); process RSS 10.0 GB; optimizer state RAM 7.15 GB (CPU, FP32) |

System RAM never exceeded ~60% used; MPS driver memory never exceeded 63% of
the recommended limit in any run. Disk: the CPU reference diagnostic consumed
4.4 GB (`runs/diag_cpu/first_step/`), the smoke run ~7.8 GB (checkpoint);
47–52 GiB free disk remained throughout. **Note:** the session began with only
~7.5 GiB free on the 1.8 TiB volume (it later rose to ~56 GiB as macOS
reclaimed purgeable space). A disk this full is a risk for future runs — the
CPU FP32 diagnostic alone needs ~4.8 GB — so free space or prune old
`runs/` artifacts before multi-GB experiments.

## 9. Errors with stack traces

### 9.1 `run.py verify` — final assertion (only failure observed so far)

```
Traceback (most recent call last):
  File "/Users/mendeza/121724-dsh-env-test/grpo-qwen3/run.py", line 140, in <module>
    main()
  File "/Users/mendeza/121724-dsh-env-test/grpo-qwen3/run.py", line 78, in main
    verify_mps.main()
  File "/Users/mendeza/121724-dsh-env-test/grpo-qwen3/verify_mps.py", line 662, in main
    assert loss_decrease_unscaled > 0.0, f"Qwen3 objective did not decrease after optimizer update: {loss_decrease_unscaled}"
AssertionError: Qwen3 objective did not decrease after optimizer update: -0.027865856885910034
```

Root cause and evidence: section 5 above (confirmed). Full stdout:
`runs/local_validation_logs/verify_v2.log`; instrumented replica output:
`runs/local_validation_logs/verify_stage6_debug.log`.

### 9.2 Other steps

No other errors occurred: regression tests, both regrades, all five precision
experiments, and the smoke test all exited 0. No OOM, no unsupported MPS
operations, no fp16 overflow (the fixed loss scale 128 never produced
nonfinite gradients), no VRAM-limit breaches.

Benign warning observed in verify/smoke logs: transformers notes that
`generation_config` defaults were adjusted for Qwen3
(`{'temperature': 0.6, 'top_p': 0.95, 'bos_token_id': 151643}`) and that
`['temperature', 'top_p', 'top_k']` generation flags "may be ignored" in some
paths — the repo passes explicit sampling parameters everywhere it matters
(generation calls in trainer/verify pass temperature/top_p/top_k explicitly),
so this did not affect any measurement here.

## 10. Suspected root causes vs confirmed findings

### Confirmed (measured on this machine)

1. **Environment/toolchain is sound.** The custom torch-mps-amd 2.15.0 build
   performs correct computations: MPS FP32 matches CPU FP32 to float32
   rounding (grad rel-L2 2.3e-05; losses/KL/EOS identical to 4–6 decimals);
   synthetic inference/backprop and OffloadedAdamW parity are exact; BF16
   inference parity within bf16 rounding with 32/32 top-1 agreement.
2. **The PR's logic passes its own tests.** 14/14 unit tests pass, including
   the 4 torch-dependent tests skipped remotely (sampled-vs-teacher-forced
   log-prob equality, clipped surrogate, AdamW parity, response alignment).
3. **Historical numbers reproduce exactly.** Regrade: baseline 762/1319,
   trained 755/1319, with the doc's +17/−4 breakdown and repetition counts.
4. **The verify failure is a measurement-convention mismatch, not a training
   bug.** `verify_mps.py` subtracts a raw-logit post-update loss (0.1468) from
   a temperature-scaled matched-policy pre-update loss (0.1189) because the PR
   changed `train_sampling_policy` default to `"matched"` while verify never
   sets it. With consistent conventions the objective decreases (+0.0059 temp
   / ≈+0.0052 raw), matching the historical +0.0053 on the same completion.
5. **BF16 policy updates are largely destroyed by quantization on this
   build.** Only 1.2–2.6% of BF16 policy weights change per optimizer step
   (vs 77–78% in FP32); the effective update is 99.6% different from the FP32
   update in element-wise L2; over 4 diagnose steps the BF16 policy barely
   learns (loss 6.93→5.91; EOS probability 0.00014→0.13; KL ≤0.17) while
   FP32/FP16 reach EOS probability ≥0.94 by step 2. Mechanism: Adam's ~1e-6
   per-weight step is below BF16's ~|w|·2⁻⁸ resolution for ~98% of weights
   and rounds to zero when the FP32 master is cast back to the policy.
6. **FP16 with fixed loss scale 128 is numerically safe and tracks FP32.**
   Gradient parity 0.79% aggregate rel-L2 (8× better than BF16), no overflow
   aborts, EOS learned by step 2 (0.942, rank 1), KL 6.79 vs CPU 7.17 at
   step 4, driver memory ≤4.4 GB.
7. **`PYTORCH_MPS_AMD_GEMM=0` changes behavior on this build** (different
   numerics, +~830 MB driver memory, marginally better BF16 gradient parity)
   but does not fix the BF16 quantization freeze.
8. **The smoke test exercises every claimed mechanism correctly** — batched
   generation, rollout/scoring alignment (MAE ≤0.022 nats), masked truncated
   samples, equal-reward zero advantages, format bonus gating, partial-window
   flush with the true denominator, policy==quantized-master invariant,
   resumable checkpoint, VRAM within limits.

### Suspected root causes (inferences — not directly confirmed)

1. **BF16 update quantization is the leading suspect for the historical EOS
   degradation / repetitive responses.** A policy whose weights barely move
   cannot learn to emit EOS after its answer, while reward pressure keeps
   pushing — consistent with "EOS degradation and repetitive responses after
   only a few optimizer steps" and with the trained eval's 858 repeated
   `####` markers and 0 canonical answers. However, the historical run also
   used the *legacy* rollout/scoring path (documented as intentionally
   mismatched at temperature 0.7), so precision and the legacy mismatch are
   confounded there. A controlled A/B (legacy vs matched, BF16 vs FP16) would
   be needed to separate them.
2. **The trained model's format shift** (canonical 113→0, no-answer 16→47) is
   plausibly driven by the legacy rollout/scoring mismatch (train-time
   behavior log-probs that disagree with scoring logits) as much as by
   precision. The smoke run with the matched policy shows healthy formats
   (1 canonical sample out of 12; markers 0–1), supporting this.
3. **Magnitude extrapolation caveat:** diagnose uses LR 1e-6 on a fixed
   3-token response with gradients 58–1097× the clip; real GRPO uses LR 3e-6
   with sampled completions and advantage-weighted gradients. Precision
   *ordering* (FP32 > FP16 ≫ BF16 for update survival) should transfer, but
   exact error magnitudes will differ in a real run.

## 11. Recommended precision mode and configuration

**Recommendation (from measured results): train with FP16 policy dtype and
fixed loss scale 128; avoid BF16 for the trainable policy on this
torch-mps-amd build; keep FP32 for references/diagnostics.**

```bash
.venv/bin/python run.py train --config configs/stability_v2.json \
    --dtype float16 --loss-scale 128 --output-dir runs/v2_fp16
```

Rationale:

- BF16's 7-bit mantissa erases ~1e-6-scale Adam steps: 97–99% of policy
  weights never move per step, KL stays ≤0.17 over 4 steps, and EOS learning
  is blocked (0.00014→0.13). This is the measured failure mode most aligned
  with the historical EOS degradation. BF16 remains fine for *inference-only*
  work (eval generation, reference scoring) where no weight update occurs.
- FP16 (10-bit mantissa) preserves 6–10× more of the update (7–12% of weights
  change per step), tracks FP32 KL within ~5% at step 4, learned EOS by step
  2, used only 3.3–4.4 GB driver memory, and cost no extra runtime vs BF16.
  The fixed loss scale 128 produced no overflows in any measured step.
- FP32-on-MPS is the accuracy gold standard (rel-L2 2.3e-05) but sits at
  5.4 GB (66% of the VRAM limit) for the diagnostic alone; combined with
  batched-rollout buffers it is a poor fit for training runs on 8 GB VRAM
  (the PR docs also warn FP32 MPS may exceed VRAM). Use it for diagnose
  references and short confirmations.

Additional configuration suggestions for the next run:

1. Keep `grad_clip=1.0` and monitor `grad_norm_raw`: diagnose showed raw norms
   58–1097 against a clip of 1.0, i.e. updates are norm-limited; if real-run
   norms stay far above the clip for many consecutive steps, the effective LR
   is clipping-dominated and worth revisiting.
2. Keep `train_sampling_policy="matched"` (the smoke run confirmed alignment
   ≤0.022 nats); do not use legacy mode except for historical reproduction.
3. If FP16 ever shows nonfinite gradients (the code aborts rather than
   silently skipping), first lower the loss scale (e.g. 64) before switching
   dtype; record any abort.
4. Optional precision ablation from the docs worth measuring next:
   `--gradient-accumulation-dtype float32_cpu` (CPU FP32 accumulation) — it
   should further reduce update quantization noise at ~2.4 GB extra CPU RAM.
5. Fix `verify_mps.py` before relying on it as a gate: set
   `cfg.train_sampling_policy = "legacy"` there, or compute the post-update
   loss with `response_logps` so both sides share one convention (section 5).
6. Re-run `run.py diagnose --device mps --dtype float16 --loss-scale 128`
   against the CPU FP32 reference after any torch/driver change — the parity
   numbers in section 6 are the baseline to compare against.
7. Free disk space before long runs (this session started at ~7.5 GiB free;
   the CPU reference diagnostic needs ~4.8 GB).

## 12. Paths to logs and JSON results

All paths relative to the repo root
(`/Users/mendeza/121724-dsh-env-test/grpo-qwen3`):

| Artifact | Path |
|---|---|
| Unit test log | `runs/local_validation_logs/unittest_v2.log` |
| Regrade logs | `runs/local_validation_logs/regrade_baseline.log`, `runs/local_validation_logs/regrade_trained.log` |
| Regrade outputs (JSON) | `runs/regraded_v2_baseline/`, `runs/regraded_v2_trained/` |
| Verify stdout (this run) | `runs/local_validation_logs/verify_v2.log` |
| Verify stage-6 debug replica | `runs/local_validation_logs/verify_stage6_debug.py`, `runs/local_validation_logs/verify_stage6_debug.log` |
| Stale verify results (main branch, do not confuse) | `verify_mps_results.json` (repo root, commit 6633657) |
| Experiment orchestrator + status | `runs/local_validation_logs/run_precision_experiments.sh`, `runs/local_validation_logs/experiment_status.txt` |
| Precision experiment logs | `runs/local_validation_logs/diag_cpu.log`, `diag_bf16.log`, `diag_fp16.log`, `diag_fp32.log`, `diag_bf16_no_custom_gemm.log` |
| Precision results (JSON) | `runs/diag_cpu/results.json`, `runs/diag_bf16/results.json`, `runs/diag_fp16/results.json`, `runs/diag_fp32/results.json`, `runs/diag_bf16_no_custom_gemm/results.json` (+ metadata.json each) |
| CPU FP32 reference tensors | `runs/diag_cpu/first_step/grad_*.pt`, `update_*.pt` (310 each, 4.4 GB measured) |
| Smoke test log | `runs/local_validation_logs/smoke_v2_local.log` |
| Smoke summary / metrics / samples | `runs/v2_smoke_local/summary.json`, `metrics.jsonl`, `training_samples.jsonl` |
| Smoke checkpoint (resumable) | `runs/v2_smoke_local/checkpoints/step_000002/` (model.safetensors, optimizer_state.pt, trainer_state.json) |
| Comparison graphs | `graphs/main_vs_v2_training_dynamics.png` (main-branch runs vs new v2 smoke: loss, reward, grad norm, driver memory per step), `graphs/precision_main_reference_vs_mps.png` (CPU FP32 main reference vs MPS FP32/BF16/BF16-noGEMM/FP16: loss, EOS probability, KL, changed-weight fraction, grad norm, update-L2 survival). Generated by `make_v2_vs_main_graphs.py` from the read-only run artifacts above |
| This report | `LOCAL_VALIDATION_REPORT.md` |

## 13. What to look at next (follow-up work)

Prioritized, based only on what was measured in this validation:

1. **Fix the `verify_mps.py` scoring convention so `run.py verify` can gate
   again.** One-line options: set `cfg.train_sampling_policy = "legacy"` in
   verify (restores historical raw-logit scoring), or compute the post-update
   loss with `response_logps` so both sides of the subtraction share one
   convention (section 5). While there, reconcile verify's sampling settings
   (`top_p=0.8, top_k=20`) with the `matched`-policy full-support contract —
   currently a silent inconsistency because verify never calls
   `validate_config`.
2. **De-confound the two candidate causes of the historical EOS degradation /
   repetition.** The precision experiments pin the mechanism (BF16 update
   quantization freeze), but the historical trained run also used the legacy
   rollout/scoring mismatch. A controlled short A/B on identical questions and
   step counts — (legacy, BF16) vs (matched, BF16) vs (matched, FP16×128) —
   measuring EOS rate, `####` repetition markers and regraded accuracy in the
   generated completions would separate precision from sampling mismatch.
3. **Next full training run: FP16 with loss scale 128**
   (`run.py train --config configs/stability_v2.json --dtype float16
   --loss-scale 128`). Monitor `grad_norm_raw` vs the 1.0 clip (diagnose showed
   58–1097× clip; a persistently clip-dominated run means the effective LR is
   clipping-limited), treat any nonfinite-gradient abort as a signal to lower
   the loss scale (64) before switching dtype, and consider
   `--gradient-accumulation-dtype float32_cpu` as the next precision ablation
   (~2.4 GB extra CPU RAM, reduces accumulation quantization noise).
4. **Evaluation protocol before claiming any improvement:** greedy validation
   subset for base vs trained checkpoint with identical decoding settings,
   multiple seeded samples reserved for the final official-test comparison
   (docs §4). The smoke test and these diagnostics are mechanics evidence
   only — never read them as reasoning improvement.
5. **Environment hygiene:** keep reduced-precision matmul accumulation
   disabled; after any torch/driver/venv change, re-run
   `run.py diagnose --device mps --dtype float16 --loss-scale 128 --reference-dir
   runs/diag_cpu` and compare against the section 6 parity numbers (the CPU FP32
   reference tensors in `runs/diag_cpu/first_step/` are the local baseline);
   watch free disk — this session started with ~7.5 GiB free and the CPU
   reference diagnostic alone needs ~4.8 GB.
6. **For independent review by another LLM:** everything needed is committed
   with this report (logs, per-step JSON results, regrade outputs, smoke
   summary/metrics/samples, graphs and the graphing script). The large
   artifacts (`runs/diag_cpu/first_step/*.pt`, smoke checkpoints) stay local by
   `.gitignore` design; regenerate them with the documented commands if a
   reviewer needs the raw tensors.

---

## Executive summary

- **Branch/commit:** `grpo-stability-v2` @ `e99f790` (PR #1 head), clean checkout, no pre-existing changes discarded.
- **Tests:** 14/14 pass (the 4 torch-dependent tests skipped remotely now run and pass here).
- **Regrade:** exactly reproduced — baseline 762/1319, trained 755/1319.
- **Verify:** all parity/stability stages pass; the single failing assertion is a scorer-convention mismatch introduced by the PR's new `matched` sampling default (verified by instrumented replica: the objective does decrease, +0.0059, under consistent conventions). Not a GPU or optimizer fault.
- **Precision:** BF16 policy updates are ~99.6% destroyed by quantization on this build (only 1–3% of weights move per step; EOS learning blocked) — the leading measured suspect for the historical EOS degradation. FP16 with loss scale 128 tracks FP32 closely (0.79% grad error, EOS learned by step 2, no overflows, ≤4.4 GB VRAM). FP32-on-MPS is bit-faithful but VRAM-heavy.
- **Smoke test:** exit 0; all nine checklist items verified, including partial-window flush, rollout/scoring alignment (≤0.022 nats), policy==master invariant, and VRAM within limits (peak 63%).
- **Recommendation:** next training run with `--dtype float16 --loss-scale 128`; keep BF16 for inference only; fix `verify_mps.py`'s scoring convention; manage disk space.
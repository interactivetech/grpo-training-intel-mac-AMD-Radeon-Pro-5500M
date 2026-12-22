# Round 4 — decision-driven learning experiments

Read [the project retrospective](../PROJECT_RETROSPECTIVE.md) first. This plan builds on the successful round-3 run at `f9c8aa1`. The goal is to establish a genuine, reproducible reasoning improvement, not merely to produce longer responses or execute more optimizer steps.

## 0. Protect the previous results

- Pull `grpo-stability-v2` with a fast-forward-only merge; record the code commit, tool versions and hardware.
- Confirm that the round-3 retained checkpoints still exist locally (weights are intentionally not committed).
- Inspect free disk, memory pressure and GPU recommended memory. Keep the VRAM guard, nonfinite checks and reduced-precision accumulation restrictions. Run experiments sequentially.
- Do not overwrite any existing results, delete useful checkpoints, or commit model weights, optimizer state, large tensors or machine-private paths. Use fresh output directories and preserve lightweight logs and predictions.

## 1. First priority: evaluate the existing models on all 128 validation questions

Run from the project root. This evaluation uses the exact round-3 config, same validation seed/order, FP16, greedy decoding, batch size 8 and 512-token cap; only the number of examples changes. Preserve each per-question `predictions.jsonl`, not just aggregate results.

```bash
git switch grpo-stability-v2
git pull --ff-only origin grpo-stability-v2

.venv/bin/python -m unittest discover -s tests -v

CFG=configs/stability_v2_full_local.json
.venv/bin/python run.py evaluate --config "$CFG" \
  --output-dir runs/v2_round4_eval128_base --greedy --split validation --max-examples 128

for step in 000005 000010 000015; do
  ckpt="runs/v2_full_local/model_checkpoints/step_$step"
  if [ ! -d "$ckpt" ]; then echo "Missing local checkpoint: $ckpt"; continue; fi
  .venv/bin/python run.py evaluate --config "$CFG" --model-path "$ckpt" \
    --output-dir "runs/v2_round4_eval128_step_$step" \
    --greedy --split validation --max-examples 128
done

ckpt=runs/v2_full_local/checkpoints/step_000016
if [ -d "$ckpt" ]; then
  .venv/bin/python run.py evaluate --config "$CFG" --model-path "$ckpt" \
    --output-dir runs/v2_round4_eval128_step_000016 \
    --greedy --split validation --max-examples 128
else
  echo "Missing local checkpoint: $ckpt"
fi
```

Record exit codes, timing and any missing checkpoint. If memory requires reducing evaluation batch size, use the same reduced batch size for every model (including base), and document the deviation. Do not regenerate lost checkpoints simply to finish this phase without agreement.

### Comparison

For each checkpoint report:

- Per-question numeric correctness (primary outcome), canonical correctness and format, EOS rate, truncation, missing answer, repeated markers, mean/median/p95 response length and eval tokens/sec.
- Confirm identical question IDs, same ground truth and no validation/training overlap.
- Join `predictions.jsonl` on `test_index` (assert uniqueness and set equality). Count base incorrect→trained correct (wins), base correct→trained incorrect (losses), ties, and paired accuracy change. Compute a paired bootstrap confidence interval (resample the 128 question pairs with replacement, fixed bootstrap seed, e.g. 10,000 replicates) or an exact McNemar test. Treat this as exploratory because multiple checkpoint comparisons are being made.
- Review a small blinded sample of disagreements to ensure the deterministic reward parser isn't driving spurious gains.
- The 128 reserve is development validation; the first 32 have already been used for exploratory comparisons. Do not tune on or repeatedly inspect the official test split.

**Decision gate:** report this phase before extending training. Carry forward the best checkpoint by the predeclared primary metric, using response length/repetition/format as secondary guardrails. A positive point estimate with a wide interval remains inconclusive. If step 10 retains promising gains, preserve it. If no checkpoint improves, do not simply extend the same run.

Estimated budget: ~9–11 minutes per 128-example checkpoint at observed batch-eval times (rough extrapolation; Mac load and generated lengths can change this). The five evaluations are far cheaper than retraining.

## 2. First controlled training arm — lower LR only

If proceeding after the evaluation, compare a fresh run at `1e-6` to round 3's `3e-6`. Retain the same 128 training IDs, ordering, validation reservation, four completions/group, 32 completion accumulation window, 256 response cap, Dr. GRPO, full-support matched sampling T=1, format bonus 0.1, KL=0, FP16 loss scale 128, CPU FP32 accumulation, seed 42, and batch-1 generation.

```bash
.venv/bin/python run.py train --config configs/stability_v2_full_local.json \
  --output-dir runs/v2_round4_lr1e6 --lr 1e-6
```

Use fresh base weights (no resume). Run baseline and retained snapshots on the full 128-question validation set, using the evaluation recipe above with distinct output paths. Compare nominal update count and also actual generated/scored token budgets, time, and informative-group counts. Do not assert LR is the cause of an outcome from a single stochastic seed. The lower LR is a stability hypothesis; quantization error may offset its benefits.

## 3. Next controlled ablations (separate, in order)

Make new config files copied from the actual successful full-run config or the selected lower-LR arm; record the exact config and change only the named variable for each ablation. Do not edit the round-3 config in place.

| Priority | Experiment | Hypothesis / decision |
|---|---|---|
| A | `train_max_new_tokens: 384` instead of 256 | Recover signal lost to truncation. Start with a memory preflight using long prompts and multiple windows; monitor driver bytes at phase boundaries. If still unsafe, keep 256 and consider an explicitly separate truncation-handling experiment. A cap change also changes Dr. GRPO's fixed denominator, so document that confound (or add a fixed-normalizer research ablation). |
| B | `format_bonus: 0.0` vs 0.1 | Test whether mathematical accuracy improves when formatting no longer creates advantages between equally correct answers. Keep format, EOS, and repetition as tracked metrics even if bonus is disabled. |
| C | `kl_coef: 0.01`, `reference_device: "cpu"` vs KL=0 | Test a frozen reference anchor against drift without a second resident MPS model. CPU reference forward may substantially increase elapsed time and RAM; preflight before full run. Never reintroduce an MPS resident reference blindly after the guard failures. |
| D | Generation batch 2 vs 1 | Compare throughput/VRAM with KL off or selected stable reference mode, identical length and precision. Batch size changes RNG streams, so compare distributions/time, not exact completion-by-completion equivalence. |

For A, before changing objective logic, inspect a sample of cap-hit responses to distinguish legitimate unfinished reasoning from verbose/repetitive failure. An unmasked zero-reward truncation arm (with EOS-required reward) is a possible separate ablation, but can penalize otherwise correct reasoning cut off by the cap; measure that trade-off rather than assuming it is universally better. Don't change the masking behavior and cap together without documenting the confound. Avoid indiscriminate increases to group size — generation dominates time, and tied rewards naturally give zero advantage.

Other worthwhile follow-ups, after these comparisons:

- If group ties remain common, test a training-only difficulty curriculum or dynamic resampling to favor questions with both correct and incorrect outcomes. Include all extra rollout cost (91% of round-3 time was generation). Keep validation untouched.
- Add CPU-chunked effective quantized vs master **update cosine**, relative L2, absolute norms and changed fraction; do not treat a norm ratio as the fraction of correctly directed learning. Consider improved weight rounding only if this diagnostics comparison justifies it, with explicit checkpoint semantics and regression tests.
- Profile MPS allocated vs driver/cache memory and measured phase times. Test explicit cache release only at safe phase boundaries and log before/after; retain the memory guard. Explore rollout batching/length bucketing and scoring-memory reductions under controlled benchmarks.

## 4. Per-window dashboard and decision criteria

Log or derive for every run:

| Category | Metrics |
|---|---|
| Reasoning | Held-out numeric accuracy, paired wins/losses, correctness by checkpoint, parser disagreement review |
| Output quality | Canonical format/correctness, EOS, repeated markers/tails, truncation, length distribution |
| Learning signal | Group counts: mixed correctness, format-only, all tied, all masked; scored vs generated tokens; zero-gradient windows; masked rate |
| Numerics | Matched rollout log-prob MAE and clip fraction, raw/clipped grad norm, finite checks, FP32 master/policy consistency, quantized update norm/cosine/error when available |
| Hardware | Generation/scoring/optimizer/checkpoint times, tokens/sec, phase-boundary peak driver/current and RAM bytes, guard aborts, free disk |

Mechanical criteria: all tests pass; no nonfinite values or unexplained sampling warnings, no out-of-budget driver allocation, no policy/master inconsistency, and actual learning updates when advantages are nonzero. Compare the new run to round 3's ~0.0018–0.0030 rollout MAE, 30.7% truncated completions, 50% signal-bearing groups (27.3% mixed-correctness groups), 40.3% scored token utilization, 14.51 generation tok/s, and 88.8% peak observed driver utilization. Targets are better informative-signal utilization and lower truncation without worsened math or output behavior; these are comparison baselines, not arbitrary pass/fail thresholds.

Research criteria: a robust positive paired accuracy change, not just increased format reward; no substantial repetition/length regression; evidence across additional seeds and a larger held-out test after selecting the protocol. Do not promise statistical significance from 128 examples. Once a promising protocol is selected, evaluate base and chosen checkpoint on all 1,319 official test examples with identical settings; ideally repeat sampled eval with multiple fixed seeds and report uncertainty. Only then consider a longer run (e.g. 2–3 epochs with early checkpoint evaluation), instead of committing a long budget before the signal and stability checks are understood.

## 5. Results handoff to the reviewer

Commit a `LOCAL_VALIDATION_REPORT_ROUND4.md` with:
- Commit, exact config and CLI commands, hardware/software, status and deviations.
- The 128-example paired analysis for existing checkpoints (phase 1), including failures/missing checkpoints and prediction files.
- If subsequent training is approved, each controlled arm's sample/metric logs, summary, validation predictions, charts and conclusions. Separate measurements from hypotheses.
- Recommendation to proceed, revise, or stop based on the criteria above.

Preserve the prior rounds and all model checkpoints locally that are needed for comparison. Commit lightweight JSON/JSONL, logs, configurations and report to `grpo-stability-v2` and push (no force-push). No weights or optimizer checkpoints in Git.

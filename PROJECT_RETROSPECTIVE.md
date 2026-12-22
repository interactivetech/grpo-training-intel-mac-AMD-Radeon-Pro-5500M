# GRPO retrospective — Rounds 1–3

Date: 2026-12-22  
Reviewed branch: `grpo-stability-v2` at `f9c8aa1676c05d6be34cd4cbfb2bb3b707615da6`  
Hardware: Intel MacBook Pro, AMD Radeon Pro 5500M (8 GB), 32 GB system RAM  
Model: Qwen3-0.6B, full-parameter GRPO with CPU FP32 master weights/AdamW state

## Executive summary

**This is a substantial engineering success, but not yet a demonstrated reasoning-training success.** The project now has a working full-parameter GRPO pipeline on AMD/MPS: all 15 unit tests and the hardware verifier pass; matched rollouts use the intended distribution; FP16 with scaled loss is viable; and a 128-question run completed 16 real optimizer updates and retained checkpoints. We should move from hardware debugging to controlled learning experiments rather than simply running more steps.

The best checkpoint reached 22/32 (68.75%) greedy validation accuracy vs 19/32 (59.38%) for the base model, but the final checkpoint returned to 19/32. That is a promising exploratory checkpoint, not evidence of a generalization gain. The strongest observed behavioral change is answer formatting; response length and truncation are the most urgent new concerns.

## 1. What changed over the project

| Stage | Outcome |
|---|---|
| Original two-question run | Established full-parameter hardware feasibility, but saved predictions showed a severe increase in repeated answer markers and accuracy regression. |
| Round 1 | Regraded historical outputs, tested reward/objective changes, diagnosed numerical precision, discovered verification scoring mismatch and inherited generation defaults. |
| Round 2 | Fixed Transformer generation-default merging and verification loss comparison. 15/15 tests pass; both FP32 and FP16 smoke runs completed. |
| Round 3 | Completed 128 questions × 4 rollouts = 512 completions, 16 optimizer updates, and five held-out checkpoint evaluations. Three previous VRAM-guard aborts were documented. |
| Research objective | Reliable improvement in mathematical reasoning remains unproven. |

### Historical baseline and trained results

The same conservative parser regraded the saved original 1,319-example evaluations:

| Metric | Original base | Original trained step 2 |
|---|---:|---:|
| Numeric correct (regraded) | 762/1,319 (57.77%) | 755/1,319 (57.24%) |
| Legacy correct | 761 | 742 |
| Repeated answer markers | 21 | 858 |
| Canonical-format completions | 113 | 0 |

The parser explains part, but not all, of the original accuracy regression. The old and new evaluations use different splits/sampling conditions, so do not compare their accuracy or marker counts directly as an apples-to-apples improvement estimate.

Source: [Round 1 report](LOCAL_VALIDATION_REPORT.md), [baseline regrade](runs/regraded_v2_baseline/results.json), [trained regrade](runs/regraded_v2_trained/results.json).

## 2. What is now validated

### Precision

Round 1 fixed-prompt diagnostic, relative aggregate gradient L2 error vs CPU FP32:

| MPS precision | Relative gradient error | Interpretation |
|---|---:|---|
| FP32 | 0.0023% | Reference/debug option |
| FP16, loss scale 128 | 0.79% | Best measured practical choice |
| BF16 | 6.28% | Poorer training precision, most small updates round away |

The round-1 diagnostic is a controlled, short fixed-completion experiment, not a guarantee of parity on every full-length sequence. Deterministic casting to BF16 at small Adam step sizes leaves only about 1–3% of policy weights changed in the fixed-completion diagnostic. FP16 is substantially better, but its effective quantized update is still not equivalent to the FP32 update.

Round 2 GPU verification compared the same fixed-response objective in eval mode before and after a real update: 0.15166515 → 0.14820749 (decrease 0.0034577). The separately logged train-mode backward loss is not used for the comparison. The verifier uses intentionally legacy sampling for its historical hardware teaching test; the real-generation matched sampler regression is a separate test. These are meaningful mechanical validations, not evidence that GRPO improves downstream accuracy.

### Corrected rollouts

| Run | Recorded/teacher-forced log-prob MAE (nats) |
|---|---:|
| Round 1 BF16 smoke (before sampler fix) | 0.0128–0.0217 |
| Round 2 FP32 smoke | 2.07e-6–3.12e-6 |
| Round 2 FP16 smoke | 0.003361 |
| Round 3 FP16 full run | 0.001797–0.002963 |

The automated Qwen3 test deliberately conflicts with inherited model defaults and verifies actual sampling scores and recorded log-probs; the runtime default-override warning also disappears. First-iteration clip fraction is 0 or very small (max 0.00038 in round 3), as expected for fresh rollouts. Zero clip fraction does **not** imply all ratios equal exactly 1. The remaining FP16 mismatch is small, not zero. Round-1 vs round-2 numerical results also differ in dtype, batch size and LR, so the change in MAE is supporting evidence, not an isolated causal estimate of the sampling fix.

### Full run (round 3)

- 16/16 actual optimizer updates, no skipped windows, finite policy/master, final quantized-policy consistency.
- FP16, fixed loss scale 128, CPU FP32 gradient accumulation, batch-1 generation, 256-token training cap, Dr. GRPO, LR 3e-6, one epoch, group size 4, 32 completions per accumulation window.
- **KL = 0.0** in the successful run; do not mistake the original KL-enabled plan for the executed configuration. Three preceding attempts hit the VRAM guard.
- 101,016 generated tokens in 6,961.9 s (14.51 tok/s), scoring 278.5 s, optimizer 330.0 s, checkpointing 82.3 s, end-to-end 7,652.7 s (~2 h 7 min).
- Peak observed MPS driver allocation 7,615,037,440 B / 8,573,157,376 B = 88.8% of the recommended limit; phase-boundary observations are not guaranteed transient peaks. Use like-for-like bytes for percentages. The round-2 FP32 and FP16 smoke ratios calculated from their summary bytes are 87.3% and 56.2%, respectively (the report mixed MB and MiB in those percentages).
- Generation accounted for 91.0% of elapsed time, making rollout efficiency the dominant throughput opportunity.

Sources: [Round 2 report](LOCAL_VALIDATION_REPORT_ROUND2.md), [verification results](verify_mps_results.json), [full-run config](configs/stability_v2_full_local.json), [full-run report](FULL_TRAINING_PERFORMANCE_REPORT.md), [summary](runs/v2_full_local/summary.json), [per-window metrics](runs/v2_full_local/metrics.jsonl).

## 3. What happened to held-out performance?

These are greedy evaluations of the same 32 questions from the 128-question reserved validation split, FP16, 512-token eval cap, batch size 8.

| Checkpoint | Correct | Accuracy | Canonical format | Correct + canonical | Repeated markers | Avg response tokens | Truncated / no answer |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base | 19/32 | 59.38% | 4 | 1 | 0 | 185 | 1 / 1 |
| Step 5 | 20/32 | 62.50% | 22 | 15 | 0 | 221 | 0 / 3 |
| Step 10 | 22/32 | 68.75% | 25 | 18 | 1 | 263 | 0 / 1 |
| Step 15 | 21/32 | 65.63% | 18 | 12 | 8 | 276 | 1 / 4 |
| Step 16 | 19/32 | 59.38% | 23 | 13 | 3 | 280 | 1 / 3 |

The strongest observed effect is formatting compliance. Step 10's +3 correct answers is interesting but the sample is small, several checkpoints were inspected, and no paired per-question comparison is committed for these evaluations. Final accuracy is flat. The validation set's average response length increased ~51% by the final checkpoint; repeated answer markers also reappear (especially step 15). The absence of a repeated 60-character tail in sampled training text is not proof that all repetition/EOS behavior is healthy.

Do not claim either a conclusive generalization gain or collapse from this 32-question trajectory. Evaluate the retained checkpoints on all 128 reserved questions first, with aligned predictions, and use the official 1,319 test examples only after deciding on the training protocol/checkpoint. Even the 128 set is development validation, not a final independent test.

Sources: [base](runs/v2_full_eval_step00/results.json), [step 5](runs/v2_full_eval_step05/results.json), [step 10](runs/v2_full_eval_step10/results.json), [step 15](runs/v2_full_eval_step15/results.json), [step 16](runs/v2_full_eval_step16_full/results.json).

## 4. Independent audit of training-signal utilization

I aggregated the committed [128 group records](runs/v2_full_local/training_samples.jsonl) (512 completions), using the recorded `masked`, `advantage`, `correct`, and `response_tokens` fields. At KL=0, only nonmasked completions with a nonzero advantage require scoring/backward. The result agrees with the cumulative scored-token count in the summary.

| Windows | Completions hitting cap | Truncation | Mean response tokens |
|---|---:|---:|---:|
| 1–4 | 9/128 | 7.03% | 154.6 |
| 5–8 | 26/128 | 20.31% | 186.0 |
| 9–12 | 58/128 | 45.31% | 223.9 |
| 13–16 | 64/128 | 50.00% | 224.7 |
| Total | 157/512 | 30.66% | 197.3 |

The first half had 35/256 truncated (13.7%) vs 122/256 (47.7%) in the second half. Even among nonmasked completions only, average length grew 156.7 → 195.4 tokens. Different training questions are sampled per window, so their difficulty may confound the trend. The length increase on the fixed validation questions makes it worth investigating rather than attributing it entirely to question difficulty.

### Generated tokens actually used for training

| Category | Tokens | Share |
|---|---:|---:|
| Nonmasked, nonzero advantage (scored) | 40,701 | 40.29% |
| Masked due to truncation | 40,192 | 39.79% |
| Nonmasked, zero advantage | 20,123 | 19.92% |
| Total | 101,016 | 100% |

Of the 128 groups:

- 64 groups had no nonzero advantage (including 18 all-masked groups).
- 64 groups had nonzero advantages; 29 of those had only correct unmasked responses (format bonus was the differentiating signal), and 35 had both correct and incorrect unmasked responses.
- 235 of 512 completions had nonzero, nonmasked advantages. There were 355 nonmasked completions; the other 120 included zero-advantage responses.
- Raw training correctness was 269/512 (52.5%) and shaped mean reward was 0.5547. These use stochastic training prompts and are not directly comparable to greedy validation accuracy.

The masked truncated responses are excluded from advantage computation and receive no direct corrective signal. This is a design trade-off rather than necessarily a bug: a response cut off before its answer might be good reasoning. But the combination of longer generations, a tight cap, format reward and zero KL is undesirable enough to test. Normalizing advantages cannot create signal in a tied group; it would also amplify small format differences relative to numerical correctness, so it is not the immediate fix.

### Reproduce this audit locally (standard library only)

From the repository root:

```python
import json
from pathlib import Path

groups = [json.loads(line) for line in
          Path("runs/v2_full_local/training_samples.jsonl").read_text().splitlines()
          if line.strip()]
completions = [c for g in groups for c in g["completions"]]
active = [c for c in completions if not c["masked"]]
signal = [c for c in active if abs(c["advantage"]) > 1e-9]
masked = [c for c in completions if c["masked"]]
tokens = lambda cs: sum(c["response_tokens"] for c in cs)
signal_groups = [
    [c for c in g["completions"] if not c["masked"]]
    for g in groups
    if any(not c["masked"] and abs(c["advantage"]) > 1e-9 for c in g["completions"])
]
print("groups, completions", len(groups), len(completions))
print("scored, masked, zero-advantage tokens",
      tokens(signal), tokens(masked), tokens(active) - tokens(signal))
print("signal groups, format-only groups, mixed-correctness signal groups",
      len(signal_groups),
      sum(all(c["correct"] for c in g) for g in signal_groups),
      sum(any(c["correct"] for c in g) and not all(c["correct"] for c in g)
          for g in signal_groups))
for start in range(0, len(groups), 32):
    quarter = [c for g in groups[start:start+32] for c in g["completions"]]
    print(start, sum(c["truncated"] for c in quarter), len(quarter))
```

This definition of scored tokens is specific to this KL=0, one-policy-iteration run; a KL-enabled or reused-rollout run can score zero-advantage samples too.

## 5. Remaining research and engineering issues

1. **Policy drift and length:** no KL anchor in the completed run, output lengths grow, truncation wastes rollouts, and format-only advantages are common. The reduced response cap was a memory mitigation, not an optimized modeling choice.
2. **Update jitter:** round-2 FP16 step-1 quantized update norm / master update norm was ~0.54. This norm ratio is not a fraction of directionally correct learning. In full-run steps 9–16 the ratio was ~3.5–3.8, consistent with rounding-boundary jitter; it is not proof of corruption. Track cosine/dot product and relative L2 between effective and master updates before proposing casting/rounding changes. FP16's short diagnostic update relative error vs FP32 remained ~0.962 despite good gradient parity.
3. **Memory:** three KL-enabled attempts hit the guard when scoring. Keep safe observed-memory limits in place. The successful run does not establish that resident MPS reference or 384/512-token training fits.
4. **Throughput:** generation dominates wall-clock time. Focus on informative groups and avoiding wasted long rollouts first; then benchmark generation batch size and phase-boundary cache release. Don't disable guard/precision checks.
5. **Statistical evidence:** training and validation questions are distinct, but the 32 validation questions are too few to reliably choose an optimal training length. Compare paired predictions, retain checkpoints, and reserve the official test split.

## 6. Recommended priority

See [Round 4 experiment plan](docs/round4_plan.md) for exact local commands and decision gates:

1. Evaluate existing base/5/10/15/16 checkpoints on all 128 validation questions before training.
2. Run a controlled lower-LR arm (1e-6 vs the committed 3e-6 run), all else held fixed.
3. Probe a 384-token training limit using identical prompts and conservative memory checks; evaluate truncation and signal utilization before committing to a larger run.
4. Ablate the formatting bonus, then test a CPU-reference KL arm separately.
5. Only after identifying evidence of stable learning, run a longer experiment, evaluate the selected model independently, and optimize throughput.

**Success criteria:** reproduce mechanically valid rollouts/updates; improve signal utilization without excessive memory, repetition or response length; obtain a positive paired held-out accuracy change that persists across a bigger evaluation and independent test. No more credit simply for counting optimizer steps.

No hardware experiments were rerun in this review. All numbers are drawn from the local agent's committed artifacts or computed from them. The interpretation and experimental priorities are reviewer recommendations, not measured outcomes.

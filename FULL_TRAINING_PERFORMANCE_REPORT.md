# Full Training Run — Performance Over Steps (Round 3)

Date: 2026-12-21 (America/New_York) · Host: Intel MacBook Pro (physical, Radeon Pro 5500M 8 GB)
Branch: `grpo-stability-v2` @ `490b8a9` (+ local uncommitted config for this run)
Config: `configs/stability_v2_full_local.json` (derived from `configs/stability_v2.json`)

## 1. Purpose and design

Generate held-out performance-over-steps for a full (non-smoke) GRPO run:
128 training questions × 4 completions, 16 optimizer windows (accumulation 32),
1 epoch, matched full-support sampling, Dr. GRPO loss, LR 3e-6, KL 0.01 with a
frozen reference, FP16 policy with loss scale 128 (round-2 measured recommendation:
54% of the master-magnitude update survives quantization vs 1–3% for BF16).

Performance over steps = greedy validation accuracy (32 reserved-validation
examples, ≤512 new tokens, batch 8) of the base model and of every retained
snapshot (light model snapshots every 5 steps + final full checkpoint), plotted
against the per-window training metrics (`graphs/full_run_performance_over_steps.png`).

Deleted before the run (disk was 35 GiB free): the three 1–2 step v2 mechanics-run
checkpoints (`runs/v2_smoke_local/checkpoints`, `runs/v2_fixed_fp32_b1/checkpoints`,
`runs/v2_fixed_fp16_b1/checkpoints`; 24.5 GB). Their metrics/summaries are
committed; the docs require fresh runs to start from the base model. Preserved:
main-era checkpoints (`verified_run`, `short_run`, `short_resume`,
`verified_resume`) and the CPU FP32 diagnose reference tensors.

## 2. VRAM-guard aborts (recorded failures) and mitigations

The trainer aborts by design when observed MPS driver allocation exceeds the
recommended 8,573 MB limit (`observe_resources`, trainer.py). Two attempts were
aborted by this guard during the scoring/backprop phase:

| Attempt | Output dir | Windows completed | Window driver peaks (MB) | Abort point | Mitigation applied |
|---|---|---:|---|---|---|
| 1 | `runs/v2_full_local_oom_attempt/` | 3 | 6,660 / 7,927 / 7,955 | window 4 scoring | `gradient_accumulation_dtype: float32_cpu` (offload microbatch grads to CPU FP32; docs option; frees ~1.2 GB resident GPU grads) |
| 2 | `runs/v2_full_local_oom_attempt2/` | 3 | 5,594 / 7,329 / 8,394 | window 4 scoring | `generation_batch_size: 1` + `train_max_new_tokens: 256` (both named by the guard's own error message; halves retained KV/logit pools and worst-case logits/activation tensors) |

Window peaks grew monotonically across windows in both attempts (MPS driver
allocator pools accumulate across varying sequence lengths), so attempt 1's
single mitigation only delayed the breach by one window. Attempt 3 (below)
applies both mitigations plus CPU FP32 accumulation and keeps KL 0.01, the MPS
reference, FP16×128 and generation batch… see §3 for the final settings.

Stack trace (identical guard in both attempts):

```
File "grpo_qwen3/trainer.py", line 749, in train
    gm, sm = observe_resources()
File "grpo_qwen3/trainer.py", line 572, in observe_resources
    raise RuntimeError("Observed MPS driver memory exceeds recommended maximum; reduce generation batch, response length, or offload the reference.")
```

## 3. Final run configuration and results (INTERIM — run in progress)

Final settings after the three aborts (all deviations documented):

| Setting | Value | Reason |
|---|---|---|
| dtype / loss scale | float16 / 128 | round-2 measured update survival 54% (vs 1–3% BF16) |
| gradient_accumulation_dtype | float32_cpu | offload microbatch grads; frees ~1.2 GB resident GPU grads (abort-1 mitigation) |
| generation_batch_size | 1 | halves retained KV pools (abort-2 mitigation, guard's own suggestion) |
| train_max_new_tokens | 256 | halves worst-case logits/activation tensors (abort-2 mitigation); truncations masked by design |
| kl_coef | 0.0 (ablation) | removes resident MPS reference + its scoring temps (~2.3 GB); docs-sanctioned controlled ablation (abort-3 mitigation). KL regularization is OFF for this run |
| reference_device | (unused, kl_coef=0) | CPU reference would add hours; MPS reference unaffordable at KL>0 |
| windows | 16 (128 questions × 4 completions, accum 32) | config default |
| snapshots | light model snapshots every 5 steps; keep_checkpoints 8 | so early snapshots survive for per-step evals |

Interim training telemetry (windows 1–5 of 16 at commit time):

| Window | Mean reward | Loss | Grad norm (raw) | Driver peak (MB) | % of 8,573 limit |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.7906 | −0.0121 | 0.714 | 4,789 | 55.9% |
| 2 | 0.7625 | −0.0125 | 0.657 | 6,520 | 76.1% |
| 3 | (plateau) | — | — | 6,520 | 76.1% |
| 4 | 0.4656 | — | — | 6,522 | 76.1% |
| 5 | 0.5719 | — | — | 6,523 | 76.1% |

Driver memory plateaus at ~6.5 GB (76% of limit) from window 2 onward — the
mitigations hold. Baseline held-out performance (step 0): greedy validation
accuracy **0.5938** on 32 reserved-validation examples at 43.5 tok/s
(`runs/v2_full_eval_step00/results.json`).

## 4. Performance over steps

INTERIM: `graphs/full_run_performance_over_steps.png` currently shows the
baseline eval point (step 0, acc 0.594) plus the first five training windows
(reward/loss/grad/VRAM/rollout-alignment). It is regenerated with all 16
windows and the per-snapshot greedy evals (steps 5/10/15 + final checkpoint)
when the chain completes; this section and the figure will be updated in a
follow-up commit.

## 5. Artifact paths

- Config: `configs/stability_v2_full_local.json`
- Run logs: `runs/local_validation_logs/train_full_v2.log`, `round3_status.txt`, `run_round3_full.sh`, `round3_chain_stdout.log`
- Failed attempts: `runs/v2_full_local_oom_attempt/`, `runs/v2_full_local_oom_attempt2/`, `runs/v2_full_local_oom_attempt3/` (metrics.jsonl, training_samples.jsonl)
- Run outputs: `runs/v2_full_local/{metrics.jsonl,training_samples.jsonl,summary.json}`, snapshots under `runs/v2_full_local/model_checkpoints/` and `runs/v2_full_local/checkpoints/`
- Evals: `runs/v2_full_eval_step*/`
- Graph: `graphs/full_run_performance_over_steps.png` (generator: `make_full_run_graphs.py`)
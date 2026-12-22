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

## 3. Final run configuration and results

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

Driver memory plateaus at ~6.5 GB (76% of limit) from window 2 onward, rising
to 7,615 MB (88.8% of limit) in later windows — the mitigations hold for the
whole run (`within_vram_limit: true`).

Final run totals (`runs/v2_full_local/summary.json`): 16/16 optimizer updates
(0 skipped), 128 questions × 4 = 512 completions, reward sum 284.0, 269/512
correct (0.525), 101,016 generated tokens at **14.51 tok/s** (batch 1), scoring
278.5 s, optimizer 330.0 s, checkpoints 82.3 s, **total 7,652.7 s = 2 h 07 m**.
Peak driver 7,615 MB (88.8% of the 8,573 MB limit), peak current 1,200 MB,
peak RAM 57.2% (RSS 12.09 GB). Final policy == quantized FP32 master; weights
finite; no fp16 overflow at loss scale 128.

Per-window telemetry (16 windows):

| Window | Reward | Loss | Grad raw | Clip coef | Rollout MAE (nats) | Driver peak (MB) | Changed weights |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.791 | −0.0121 | 0.714 | 1.000 | 0.0029 | 4,789 | 18.9% |
| 2 | 0.762 | −0.0128 | 0.681 | 1.000 | 0.0025 | 6,520 | 22.6% |
| 3 | 0.672 | +0.0014 | 1.024 | 0.977 | 0.0026 | 6,520 | 18.2% |
| 4 | 0.466 | −0.0035 | 0.630 | 1.000 | 0.0024 | 6,522 | 15.5% |
| 5 | 0.572 | +0.0132 | 0.728 | 1.000 | 0.0024 | 6,523 | 14.6% |
| 6 | 0.475 | −0.0041 | 0.495 | 1.000 | 0.0019 | 6,527 | 13.0% |
| 7 | 0.638 | −0.0112 | 0.903 | 1.000 | 0.0018 | 6,532 | 12.5% |
| 8 | 0.809 | +0.0182 | 0.694 | 1.000 | 0.0023 | 7,606 | 11.9% |
| 9 | 0.650 | +0.0000 | 0.056 | 1.000 | 0.0026 | 7,606 | 11.0% |
| 10 | 0.328 | −0.0087 | 0.996 | 1.000 | 0.0025 | 7,606 | 11.3% |
| 11 | 0.666 | −0.0041 | 0.698 | 1.000 | 0.0020 | 7,606 | 11.0% |
| 12 | 0.306 | −0.0033 | 1.417 | 0.706 | 0.0030 | 7,606 | 11.1% |
| 13 | 0.400 | +0.0042 | 1.292 | 0.774 | 0.0030 | 7,615 | 10.9% |
| 14 | 0.366 | +0.0033 | 1.470 | 0.680 | 0.0027 | 7,615 | 10.7% |
| 15 | 0.609 | +0.0020 | 0.983 | 1.000 | 0.0024 | 7,615 | 10.6% |
| 16 | 0.366 | −0.0006 | 0.150 | 1.000 | 0.0026 | 7,615 | 9.8% |

FP16 changes 9.8–22.6% of policy weights per window (vs 1–3% measured for BF16
in round 1 §6); quantized-update L2 is comparable to or exceeds the master
update L2 (re-quantization jitter), i.e. the policy genuinely moves. PPO clip
fraction is ~0 everywhere (0.00038 max, window 16): recorded behavior
log-probs match scoring, as expected at policy iteration 1 with matched
sampling.

Completion quality over the run: 355/512 (69.3%) EOS-terminated, 157 (30.7%)
hit the 256-token cap and were masked (excluded from advantages and
denominators), 200 canonical-format completions, 298 `####` markers, and
**zero completions with a repeated 60-char tail** — no EOS degradation or
repetition collapse, in contrast to the historical trained eval (858 repeated
markers, 0 canonical answers on 1,319 test outputs).

## 4. Performance over steps

Greedy validation accuracy (32 reserved-validation examples, ≤512 new tokens,
batch 8; `runs/v2_full_eval_step*/results.json`):

| Step | Source | Accuracy | Correct | Truncated | No answer | Avg tokens | Eval time |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | base model | 0.5938 | 19/32 | 1 | 1 | 185 | 121 s |
| 5 | light snapshot | 0.6250 | 20/32 | 0 | 3 | 221 | 130 s |
| 10 | light snapshot | **0.6875** | 22/32 | 0 | 1 | 263 | 150 s |
| 15 | light snapshot | 0.6562 | 21/32 | 1 | 4 | 276 | 154 s |
| 16 | final checkpoint | 0.5938 | 19/32 | 1 | 3 | 280 | 155 s |

Reading, honestly: 16 optimizer steps at LR 3e-6 move held-out accuracy within
binomial noise (±1 question = ±0.031 at n=32; binomial SD ≈ 0.087). The
0.594 → 0.688 → 0.594 trajectory is **not** evidence of reasoning improvement
in either direction; it shows the pipeline end-to-end and that the policy is
neither collapsing nor measurably improving in 16 steps. Average response
length grows 185 → 280 tokens across checkpoints (the policy writes longer
solutions), with no_answer counts fluctuating 1–4.

Figure: `graphs/full_run_performance_over_steps.png` (4 panels: held-out
accuracy per step; window reward vs held-out accuracy; loss + grad norm with
clip line; rollout MAE + driver-memory peak vs the VRAM limit).

Next steps implied by this run:

1. **More steps before judging learning:** 16 updates at LR 3e-6 are too few
   and the eval set too small (n=32) to resolve a trend. A multi-epoch run
   with ≥128-example greedy evals per checkpoint (and seeded sampled evals for
   variance) is needed before claiming or denying improvement.
2. **Response-cap trade-off:** the 256-token cap masks 30.7% of completions on
   the full question mix (vs ~8% at smoke scale). If VRAM headroom allows on
   later attempts, raise the cap; masked samples are excluded from learning,
   so a high mask rate wastes rollouts.
3. **KL ablation accounting:** this run trained with kl_coef 0 to fit VRAM. A
   KL-regularized run needs either the CPU reference (hours of extra scoring)
   or a VRAM plan that fits policy + grads + reference simultaneously.
4. **Keep the guard:** the VRAM aborts happened during scoring-phase spikes on
   long completions; later windows peaked at 88.8% of the limit even after
   mitigation, so any config change (longer cap, batch >1, KL on) should be
   re-smoked first.

## 5. Artifact paths

- Config: `configs/stability_v2_full_local.json`
- Run logs: `runs/local_validation_logs/train_full_v2.log`, `round3_status.txt`, `run_round3_full.sh`, `round3_chain_stdout.log`
- Failed attempts: `runs/v2_full_local_oom_attempt/`, `runs/v2_full_local_oom_attempt2/`, `runs/v2_full_local_oom_attempt3/` (metrics.jsonl, training_samples.jsonl)
- Run outputs: `runs/v2_full_local/{metrics.jsonl,training_samples.jsonl,summary.json}`, snapshots under `runs/v2_full_local/model_checkpoints/` and `runs/v2_full_local/checkpoints/`
- Evals: `runs/v2_full_eval_step*/`
- Graph: `graphs/full_run_performance_over_steps.png` (generator: `make_full_run_graphs.py`)

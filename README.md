# Full-parameter GRPO on Qwen/Qwen3-0.6B + GSM8K on AMD/MPS

> **v2 stability experiments:** See [the local testing guide](docs/stability_v2.md) for
> offline regrading, exact rollout log-prob capture, configurable GRPO/Dr. GRPO/DAPO,
> CPU/MPS precision diagnostics, batched rollouts, and new experiment configs.
> The original measurements below are historical; they used the legacy parser
> and sampling settings. New GPU paths require validation on your Mac.


This project implements full-parameter GRPO training for Qwen3-0.6B on GSM8K on an Intel MacBook Pro with an AMD Radeon Pro 5500M (8 GB VRAM), using the community [`torch-mps-amd`](https://paperniuk.com/torch-mps-amd/) PyTorch wheels.

## Hardware and software environment

Measured environment:

- macOS 15.7.4 (`Darwin ... RELEASE_X86_64`)
- Intel Core i9-9880H (8 physical cores, 16 logical threads)
- AMD Radeon Pro 5500M, 8 GB VRAM, Metal 3
- Python 3.12.1 project venv (`grpo-qwen3/.venv`)
- `torch==2.15.0` + `torchvision==0.29.2` from the torch-mps-amd PEP 503 wheel index
- PyTorch reports `torch.backends.mps.is_available() == True`, `torch._C._mps_get_core_count() == 24`
- `torch.mps.recommended_max_memory() == 8573157376` bytes (~8 GB nominal limit)

`torch-mps-amd` wheels require Python 3.12 and macOS 15+. Keep fp16 accumulation off for training (`torch.backends.mps.matmul.allow_fp16_accumulation = False`); the default exact BF16/FP16 GEMM mode accumulates in FP32 and rounds once.

## Installation

The workspace already has a Python 3.12 venv, but a clean setup is:

```bash
cd grpo-qwen3

# Python 3.12 venv (uv is the easiest option)
uv venv .venv --python 3.12

# AMD/MPS PyTorch wheel — install torch and matching torchvision together
UV_CACHE_DIR=.uv-cache uv pip install --python .venv/bin/python \
  torch==2.15.0 torchvision==0.29.2 \
  --extra-index-url https://paperniuk.github.io/torch-mps-amd/whl/

# macOS-compatible dependencies pinned to validated versions
UV_CACHE_DIR=.uv-cache uv pip install --python .venv/bin/python \
  transformers==4.57.1 tokenizers==0.22.2 accelerate==1.2.1 \
  datasets==3.1.0 pyarrow==19.0.0 pandas==3.1.2 numpy==2.2.4 \
  psutil==7.2.2 huggingface-hub==0.36.2 safetensors==0.4.5 tqdm==4.70.2
```

Why these versions matter on macOS:

- `torch-mps-amd` 2.15.0 is built without distributed support. Transformers 4.51.3 unconditionally imports `torch.distributed.tensor`, which fails with this wheel. Transformers **4.57.1** guards that import with `torch.distributed.is_available()` and loads Qwen3 cleanly.
- NumPy 2.2.4 is needed by the installed pandas/datasets versions and works with torch-mps-amd 2.15.
- The official verl GSM8K script imports `verl.utils.misc.hdfs_io`. Verl targets CUDA/Linux clusters, and for macOS we adapt the preprocessing script to remove that dependency and write local parquet files with datasets + pyarrow.
- Hugging Face cache files are already present locally. The code uses `local_files_only=True` for Qwen/Qwen3-0.6B and tokenizer loading; GSM8K preprocessing can run offline from cached Arrow files.

## GSM8K preprocessing (adapted official verl script)

Source commit: [`f46cf8c2efbc6109a33facfcd563931bbd0764c8`](https://raw.githubusercontent.com/verl-project/verl/f46cf8c2efbc6109a33facfcd563931bbd0764c8/examples/data_preprocess/gsm8k.py).

Run:

```bash
cd grpo-qwen3
HF_HUB_OFFLINE=1 ../grpo-qwen3/.venv/bin/python prepare_gsm8k.py \
  --local_save_dir data/gsm8k --offline
```

The adapted script preserves:

- `data_source = "openai/gsm8k"`
- `instruction_following = "Let's think step by step and output the final answer after \"####\"."`
- `extract_solution()` regex and comma stripping
- verl-style fields: `prompt`, `ability`, `reward_model`, `extra_info` with split/index/question/answer
- train/test split separation

Generated files:

- `data/gsm8k/train.parquet`: **7,473** training rows
- `data/gsm8k/test.parquet`: **1,319** test rows

The preprocessing script copies cached GSM8K Arrow files into the writable workspace directory before `datasets.map()` so temp Arrow files do not try to write into a read-only Hugging Face cache (sandbox-compatible macOS adaptation). It validates the test count is exactly 1,319. Trainer reads only the train split; the evaluator reads the test split and verifies that train/test raw question texts are disjoint (GSM8K train and test restart row numbering from 0 independently, so overlap must be checked by question text, not numeric row indices).

## Verifying torch-mps-amd GPU acceleration

Run the verification suite:

```bash
cd grpo-qwen3
../grpo-qwen3/.venv/bin/python verify_mps.py
# or
../grpo-qwen3/.venv/bin/python run.py verify
```

It verifies, with CPU vs AMD/MPS numerical parity and assertions:

1. **Inference parity**: BF16 linear layer on CPU vs MPS (`nn.Linear` 1024→3072) and FP32 reference rounding parity; argmax agreement.
2. **Backpropagation parity**: BF16 linear MSE loss backward gradients wrt weights and input on CPU vs MPS, finite/nonzero gradients, relative gradient error tolerances.
3. **OffloadedAdamW parameter-update formula parity**: custom RAM-offloaded AdamW against CPU `torch.optim.AdamW` FP32 updates, including moments, decoupled weight decay, bias correction, gradient norm, BF16 quantization, GPU policy vs quantized FP32 master equality, and changed parameters/elements.
4. **End-to-end synthetic MLP training loop**: forward, backward, AdamW updates, finite gradients, loss decrease, policy/master consistency.
5. **Qwen/Qwen3-0.6B inference parity**: official cached BF16 model forward logits CPU vs AMD/MPS, top-1/top-5 agreement, cosine similarity, finite logits.
6. **Qwen3 MPS generation**: sequential batch-size-1 decode on AMD/MPS producing nonempty text and throughput/memory metrics.
7. **Rule-based GSM8K reward unit tests**: final numerical answer extraction and equality to ground truth.
8. **Real Qwen3 gradient checkpointing backward + optimizer update** on a GSM8K-style completion:
   - gradient checkpointing enabled (`use_reentrant=False`)
   - teacher-forced response-token loss backward
   - all trainable parameters receive gradients (`params_with_grad == 310`, 596,049,920 parameters)
   - finite nonzero gradient norm, clipping to configured norm
   - FP32 master weights and moments finite
   - GPU BF16 policy parameters match quantized FP32 master weights for all parameters
   - actual parameter values changed after AdamW update and objective loss decreased

Results are saved to `verify_mps_results.json` and stdout to `verify_stdout.log`.

### Measured verification results

Run:

```bash
cd grpo-qwen3
../grpo-qwen3/.venv/bin/python run.py verify
```

All verification checks passed (`all_checks_passed: true`; inference, backpropagation, parameter updates, Qwen3 inference parity, Qwen3 MPS generation, Qwen3 gradient-checkpointing backward, and offloaded AdamW update checks all true):

- Environment: `torch 2.15.0`, `torchvision 0.29.2`, `transformers 4.57.1`, MPS available/built, 24 MPS cores, recommended max memory 8,573,157,376 bytes (~8 GB), `allow_fp16_accumulation=False`.
- Synthetic BF16 inference parity (`32x1024` input, `3072x1024` weight): CPU/MPS max abs diff `0.001953125`, mean abs diff `4.43e-8`, top-1 agreement `32/32` rows, FP32-reference rounding max diff `0.00390625`.
- Synthetic BF16 MSE backpropagation parity: CPU/MPS loss `1.140625` both, weight/input gradient max abs diff `0.0`, gradient norm nonzero/finite, GPU current `6.372 MB`, driver `42.82 MB`.
- OffloadedAdamW formula parity against CPU `torch.optim.AdamW` FP32: gradient norm `0.7896057461`, 3 parameters with gradients, master weights / `exp_avg` / `exp_avg_sq` max diff all `0.0`, BF16 policy matched quantized FP32 master for all parameters, 3 changed parameters, `6,176` changed elements, optimizer step count 1.
- Synthetic MLP training: 5 optimizer steps, loss decreased `0.8671875` → `0.8125` (`0.0546875` decrease), finite gradients/weights, BF16 policy matched quantized FP32 master, 4 changed parameters / `808` changed elements.
- Qwen/Qwen3-0.6B inference parity (35 prompt tokens): CPU vs MPS BF16 forward logits cosine similarity `0.9995945351`, top-1 token id `17` on both CPU/MPS, top-5 overlap `4/5`, logits max abs diff `0.875`, mean abs diff `0.0801774561`; GPU current `1,217.38 MB`, driver `1,262.32 MB`.
- Qwen3 MPS generation (max 64 new tokens): produced `12` tokens in `5.0141 s` (`2.39 tokens/s`), response `2 + 2 = 4\n\n#### 4`; GPU current `1,217.38 MB`, driver `1,271.25 MB`.
- GSM8K reward rule unit tests: all passed (7 cases covering `####`, commas/currency, `3####`, `\boxed{}`, `Final Answer`, mismatch, and missing answer).
- Real Qwen3 gradient-checkpointing backward + optimizer update on train row 0 (`72` ground truth, 100 response tokens, rule reward `1.0`, advantage sign `+1`):
  - gradient checkpointing enabled with `use_reentrant=False`;
  - all **310** trainable parameter tensors received gradients (**596,049,920** parameters);
  - nonzero finite gradient norm `3.895161572999736`, clipped to ≈`1.0` (`clip_coef=0.2567287598366875`), gradient finite/nonzero;
  - unscaled objective loss before update `0.15201151371002197` → after update `0.1466900110244751`, decrease `0.005321502685546875`; optimizer update time `14.04655 s`;
  - optimizer state in CPU RAM `7,152,599,040` bytes (~7.15 GB decimal); policy GPU weights `1.192 GB`;
  - initial/final FP32 master and BF16 policy finite; BF16 policy matches quantized FP32 master for all parameters; 247 parameters changed (`7,167,025` quantized elements changed);
  - GPU current `1,390.40 MB`, driver `3,692.48 MB`, recommended max `8,573.16 MB`; RAM used `61.4%`.
- Memory peaks across verification stages: GPU current `2,419,669,504` bytes (~2,419.67 MB), GPU driver `3,692,478,464` bytes (~3,692.48 MB), RAM used `18,512,707,584` bytes (~18.51 GB), process RSS `12,406,587,392` bytes (~12.41 GB). All GPU peaks stay below the 8 GB recommended limit.

## Evaluation protocol (identical before and after training)

Evaluation is on **all 1,319 GSM8K test questions**, using **pass@1** = fraction of questions whose final numerical answer matches ground truth.

Fixed evaluation settings (`configs/baseline.json`, also used by trained checkpoint evaluation):

- Qwen3 official non-thinking mode recommendation:
  - `enable_thinking=False`
  - `do_sample=True`, `temperature=0.7`, `top_p=0.8`, `top_k=20`, `min_p=0`
  - `max_new_tokens=1024`
  - evaluation batch size: **16** (kept VRAM-safe; batch 24/32 exceeded the 8 GB limit on this machine)
  - deterministic batch seeds: `eval_seed + batch_index` (`eval_seed=12345`)
- Prompt chat template built from the verl-preprocessed GSM8K prompt.
- Left-padding with pad token, attention mask for padded positions.
- Response tokens truncated at the first EOS/im_end token; decoded without special tokens.
- Rule-based reward parser mode: `final_numeric`.
- Evaluator enforces `torch.mps.driver_allocated_memory()` ≤ `torch.mps.recommended_max_memory()` after each batch and aborts if exceeded.
- Logs per batch: correct count, response tokens, generation time, throughput, GPU driver/current memory, RAM used percent, process RSS.
- Predictions saved to `predictions.jsonl`, batch logs to `eval_log.jsonl`, summary to `results.json`.

The evaluator reports:

- Primary `pass_at_1` using robust final numerical answer extraction (after final `####`, numeric-before-marker fallback such as `3####`, `\boxed{}` fallback, Final Answer phrase fallback) and exact Decimal equality to ground truth.
- `strict_format_pass_at_1` as a diagnostic using strict `#### <number>` immediate numeric format.

### Rule-based reward function

`grpo_qwen3/reward.py`:

- `extract_final_answer(text, mode)` normalizes to Decimal, strips commas/trailing dots/currency signs.
- `reward_score(text, ground_truth, mode)` returns 1.0 iff final numerical answer equals ground truth, else 0.0.
- Primary mode `final_numeric` accepts numeric answers even when Qwen3 formatting deviates (e.g. `3####`, `#### Final Answer: 3 bolts`, `\boxed{18}`), where the numerical value still matches GSM8K ground truth. Unit tests verify examples. Strict mode is available as diagnostic/configurable option.

### Baseline evaluation command

```bash
cd grpo-qwen3
../grpo-qwen3/.venv/bin/python run.py evaluate --config configs/baseline.json
# or python -m grpo_qwen3.evaluator --config configs/baseline.json
```

This was run **before training**. Results: `runs/baseline_eval/results.json`, predictions `runs/baseline_eval/predictions.jsonl`, batch logs `runs/baseline_eval/eval_log.jsonl`, stdout `runs/baseline_eval/eval_stdout.log`.

Measured baseline results on the full **1,319-question test split**:

- **Primary pass@1 (final-answer numeric rule):** `761 / 1,319 = 0.5769522365428355` (**57.70%**).
- Strict-format diagnostic pass@1 (`strict_after_hash`): `495 / 1,319 = 0.3752843063` (37.53%).
- Generated response tokens: `230,673`, average `174.88` tokens/question; truncated responses `1`, no final numerical answer `3`.
- Total generation time `7,613.62 s`, total evaluation wall time `7,620.80 s`, average throughput `30.2974 tokens/s`.
- Peak GPU current memory `1,199,890,688` bytes (~1,199.89 MB); peak GPU driver memory `6,675,361,792` bytes (~6,675.36 MB), below recommended `8,573,157,376` bytes (~8,573.16 MB) — `within_vram_limit=true`.
- Peak system RAM used `19,136,679,936` bytes (~19.14 GB, 55.70%); predictions count `1,319`, correct `761`, strict correct `495`, batch logs `83`.

## GRPO training design

Implemented in `grpo_qwen3/trainer.py`, optimizer in `grpo_qwen3/optimizer.py`.

### Full-parameter training, no LoRA

- Policy model: official cached `Qwen/Qwen3-0.6B` BF16 weights (28 layers, hidden 1024, vocab 151936, tied embedding/lm_head).
- Trainable parameters: **310 tensors**, **596,049,920 parameters** (embedding/lm_head tied parameter counted once; gradients flow through both paths).
- All parameters are optimized; no LoRA/adapters/quantization.

### Memory layout: GPU BF16 policy, RAM FP32 master and AdamW states

- GPU holds BF16 policy weights (~1.19 GB decimal / ~1.12 GiB) and BF16 autograd gradient buffers during backward (~1.19 GB decimal / ~1.12 GiB).
- `OffloadedAdamW` keeps on **system RAM (CPU FP32 tensors)**:
  - FP32 master weights: 596,049,920 × 4 bytes ≈ 2.384 GB decimal (~2.22 GiB)
  - AdamW `exp_avg` (m): same ≈ 2.384 GB decimal (~2.22 GiB)
  - AdamW `exp_avg_sq` (v): same ≈ 2.384 GB decimal (~2.22 GiB)
  - total optimizer state ≈ **7.153 GB decimal (~6.66 GiB)** in system RAM.
- Optimizer step moves accumulated BF16 GPU gradients to CPU FP32, computes global gradient norm/clipping on CPU FP32, applies AdamW on CPU, then copies updated FP32 master back to GPU BF16 parameters in chunks (`optimizer_chunk_size=1,000,000` elements default; a chunk temp is only a few MB, never a full FP32 GPU weight copy).
- No optimizer moments or master weights are ever allocated/stoured on MPS.
- `optimizer.save_state()` writes CPU FP32 master + moments, enabling exact checkpoint resume.

### Mixed precision

- Policy weights and activations/autograd gradients are **BF16** on AMD/MPS.
- Optimizer master weights and moments are **FP32** on CPU/system RAM, and AdamW update arithmetic/gradient clipping/norm are FP32 CPU.
- Autocast is enabled for MPS BF16 compute (`cfg.autocast=True`); `allow_fp16_accumulation=False` (exact fp32-accumulating custom kernels). Config allows BF16/FP16 policy dtypes; BF16 is used for measured runs.

### Memory-minimizing execution

- **Microbatch size = 1**: each generated completion and teacher-forced scoring forward/backward processes exactly one sequence.
- **Four completions sequentially per question**: G=4 completions generated one at a time with `model.generate` batch size 1; no batched completion sampling.
- **Gradient checkpointing**: enabled on all Qwen3 decoder layers (`model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})`); backward recomputes layer activations instead of storing all activations. Scoring forward passes explicit `use_cache=False`. Generation runs in eval mode so gradient checkpointing does not interfere with KV-cache decoding.
- **Gradient accumulation**: configurable `gradient_accumulation_steps`, default **4** (must be a multiple of `group_size=4` so optimizer updates never occur mid-group). Backward scoring runs one completion at a time; gradients accumulate in GPU `.grad` buffers across the accumulation window. After K microbatch completions, optimizer performs one AdamW update on accumulated gradients and resets gradients (`set_to_none=True`).
  - With K=4, one optimizer update per question; K=8 = two questions per optimizer update; etc.
  - Configurable K values tested: only multiples of group_size accepted.
- **Sequential scoring**: each completion is scored teacher-forced with one forward/backward; only nonzero-advantage completions need backward unless KL penalty enabled.

### GRPO objective

For each question x with G=4 sampled completions y_i and response token log-probs log π(y_{i,t}|x,y_i,<t):

1. Rule reward: `r_i = 1` if final numeric answer equals ground truth else `0`.
2. Group relative advantage normalization:
   ```
   mean = (1/G) Σ r_i
   std  = sqrt(Σ(r_i - mean)^2/(G-1))   (unbiased sample std; configurable std_unbiased)
   A_i  = (r_i - mean) / (std + advantage_eps)   (eps default 1e-4)
   ```
   Configurable `advantage_normalize`, `advantage_std_unbiased`, `advantage_eps`. Groups with identical rewards get std=0 → A_i=0 → no gradient signal (skipped optimizer update rather than fake update).
3. Per-completion objective (TRL-style GRPO token mean loss):
   ```
   L_i = -A_i * (1/n_i) Σ_t log π(y_{i,t}|x,y_i,<t)
       + kl_coef * KL_penalty_i
   ```
   where optional KL penalty (`kl_coef > 0`) uses frozen reference-model log-probs and TRL k3 estimator:
   ```
   KL_i,t = exp(log π_ref(y_{i,t}) - log π(y_{i,t})) - (log π_ref(y_{i,t}) - log π(y_{i,t})) - 1
   ```
   KL penalty is disabled in measured runs (`kl_coef=0`); the config supports optional KL regularization (loads frozen original base model copy; uses extra VRAM/RAM, so beta>0 should be tested against the 8 GB limit).
4. Gradient accumulation scaling: each microbatch backward uses `loss_i / gradient_accumulation_steps`. Summing gradients over K microbatch completions yields mean completion objective over K completions (TRL grpo loss normalization). Training loss logged per optimizer update is this objective loss (including scaled KL term diagnostic if enabled).
5. Gradient clipping: global norm computed on CPU FP32 gradients from accumulated window; clipped to `grad_clip` (default 1.0) with clip coefficient logged. Non-finite gradients/loss raise numerical stability errors.
6. AdamW update (`lr=1e-5` in measured short/full configs, decoupled weight decay; configurable optimizer_lr/betas/eps/weight_decay/chunk_size/grad_clip).

### Major configurable hyperparameters (`grpo_qwen3/config.py`)

JSON config files set every major hyperparameter; CLI overrides are available for output dir, epochs, optimizer steps, lr, evaluate batch/max tokens/model path. Fields include:

- Model/data: `model_name`, `model_path`, `train_parquet`, `test_parquet`, `output_dir`, `checkpoint_dir`
- Precision: `dtype`, `autocast`, `allow_fp16_accumulation`
- Memory/method: `gradient_checkpointing`, `gradient_checkpointing_use_reentrant`, `microbatch_size` (must be 1), `group_size` (4 for required runs), `gradient_accumulation_steps` (multiple of group_size), `train_enable_thinking`
- Sampling: `train_max_new_tokens`, `train_do_sample`, `train_temperature`, `train_top_p`, `train_top_k`, `train_min_p`, `train_repetition_penalty`; training measured runs use official non-thinking settings temp 0.7/top_p 0.8/top_k 20/max512.
- Dataset iteration: `epochs`, `max_train_examples`, explicit `train_indices`, `shuffle_train`, `max_optimizer_steps`
- Objective/reward: `reward_mode`, `advantage_normalize`, `advantage_std_unbiased`, `advantage_eps`, `kl_coef`
- Optimizer: `optimizer_lr`, `optimizer_betas`, `optimizer_eps`, `optimizer_weight_decay`, `optimizer_chunk_size`, `grad_clip`
- Checkpoint/logging: `checkpoint_every_steps`, `keep_checkpoints`, `log_every_steps`
- Evaluation: `eval_enable_thinking`, `eval_do_sample`, `eval_temperature`, `eval_top_p`, `eval_top_k`, `eval_min_p`, `eval_repetition_penalty`, `eval_max_new_tokens`, `eval_batch_size`, `eval_seed`

Configs:

- `configs/baseline.json`: baseline evaluate settings (batch16 max1024 seed12345 etc.; model base).
- `configs/short.json`: memory/stability smoke-test config:
  - explicit train rows `[3620, 4833]`; deterministic seed42 shuffle turns this initial list order into epoch0 order `[4833, 3620]`. Pilot probes on the base model measured row3620 rewards `[0,0,0,1]` and row4833 rewards `[1,1,0,1]`; in the smoke run row4833 is updated first, changing the policy so row3620 subsequently produces rewards `[0,0,0,0]` and its optimizer update is correctly skipped.
  - epochs=1, lr=1e-5, grad_clip=1.0, checkpoint_every_steps=1, keep_checkpoints=2
  - output_dir `runs/short_run`, checkpoint_dir `runs/short_run/checkpoints`
  - microbatch=1, group=4, grad_accum=4, gradient checkpointing (`use_reentrant=False`), BF16 autocast, kl_coef=0, reward_mode `final_numeric`
- `configs/verified.json`: measured verified full-parameter GRPO training/resume/evaluation config:
  - explicit train rows `[4833, 3620]`; deterministic seed42 shuffle of this initial list order gives epoch0 order `[3620, 4833]`. On base weights row3620 has rewards `[0,0,0,1]` and row4833 has rewards `[1,1,0,1]`, so both groups produce nonzero normalized advantages and are updated.
  - epochs=1 (2 training rows × 1 epoch = 2 questions / 8 completions), lr=1e-5, grad_clip=1.0, weight_decay=0, optimizer chunk 1M
  - checkpoint_every_steps=1, keep_checkpoints=2, log_every_steps=1
  - output_dir `runs/verified_run`, checkpoint_dir `runs/verified_run/checkpoints`
  - train sampling non-thinking official temp0.7/top_p0.8/top_k20/min_p0/max512; reward_mode `final_numeric`
  - evaluation settings identical to baseline (`eval_enable_thinking=false`, `eval_do_sample=true`, temp0.7, top_p0.8, top_k20, max_new_tokens1024, batch16, seed12345)
  - Note: explicit list order matters because `random.Random(seed).shuffle(order)` shuffles the list in place; the verified config therefore intentionally differs from `configs/short.json` while selecting the same two GSM8K train rows. This run produced a periodic mid-run checkpoint at optimizer step 1 (`epoch0`, `next_position=1`, `is_final=false`) and periodic/final checkpoint at optimizer step 2 (`epoch1`, `next_position=0`, `is_final=true` after final reuse), enabling checkpoint-resume verification and a healthy post-training checkpoint evaluation.
- `configs/full.json`: larger hardware-feasible subset configuration (available for scaling; not the measured verified run in this session):
  - epochs=1, deterministic seeded subset `max_train_examples=100` from 7,473 train rows (seed42 shuffle selection)
  - lr=1e-5, grad_clip=1.0, weight_decay=0, optimizer chunk 1M
  - checkpoint_every_steps=50, keep_checkpoints=2, log_every_steps=1
  - output_dir `runs/full`, checkpoint_dir `runs/full/checkpoints`
  - train sampling non-thinking official temp0.7/top_p0.8/top_k20/max512; reward_mode `final_numeric`
  - evaluation settings identical to baseline (`eval_batch_size=16`, `eval_max_new_tokens=1024`, seed12345, etc.)
  - Note: the implementation supports the entire 7,473-row training split when `max_train_examples` is omitted or set to 7473. This config is a bounded 100-example ×1-epoch full-parameter GRPO configuration; it was not executed as the verified run here because of runtime on the 8 GB AMD/MPS machine. The verified run uses `configs/verified.json`.
- Training subset selection is deterministic for checkpoint resume (`train_indices` explicit or seeded shuffle subset; epoch order seed deterministic). RNG seeds per completion are deterministic from config seed, epoch, train row index, completion index.

### Logging

Written under `output_dir` (e.g. `runs/full`):

- `metrics.jsonl`: optimizer update events and checkpoint events. Per optimizer update:
  - event (optimizer_update / optimizer_update_skipped), optimizer_step, epoch, train row indices
  - group rewards/advantages, flattened rewards/advantages, mean_reward, n_completions K, n_groups
  - training loss objective, KL scaled term diagnostic
  - grad_norm_raw/clipped, clip_coef, params_with_grad, gradient_finite
  - optimizer update time; generation/scoring times; tokens generated/scored; throughput tokens/s; optimizer updates/s; step phase time
  - window GPU peak current/driver bytes; cumulative GPU peak current/driver bytes; GPU current/driver bytes and recommended max bytes; RAM used percent/bytes, process RSS; optimizer state RAM bytes; policy GPU bytes
  - cumulative counters: completed questions/groups/completions, reward sum/correct completions/mean reward, generated/scored tokens, loss sum/mean loss per update, skipped zero-gradient updates, gen/scoring/optimizer/training time, cumulative throughput, cumulative checkpoint time
- `training_samples.jsonl`: per-question generated group completions (question, ground truth, completions text, response token length, EOS/truncation, extracted answer, reward, advantages, seed, generation time, group mean/std).
- `summary.json`: final cumulative metrics, memory peaks, optimizer updates/skips, mean reward/correct rate, loss stats, throughput, config snapshot, checkpoint path, trainer_state path, weights finite and policy/master consistency checks.
- Checkpoint directories (`checkpoints/step_000NNN`):
  - policy checkpoint files: `config.json`, generation config, Qwen safetensors BF16 weights, tokenizer files (`tokenizer.save_pretrained`)
  - `optimizer_state.pt`: CPU FP32 master weights + Adam `exp_avg`/`exp_avg_sq`, step_count; ~7 GB state file
  - `trainer_state.json`: epoch, next question position, optimizer step, pending gradient accumulation (0 at checkpoint boundary), cumulative counters/timing/peaks, config snapshot, checkpoint_dir, saved timestamp, final/stopped flags
- Checkpoint retention: newest `keep_checkpoints` directories retained; final checkpoint is never deleted. Fresh periodic checkpoint saves log checkpoint events (`checkpoint`, path, fresh/reused, bytes model/tokenizer vs optimizer file, save time, cumulative checkpoint time, retained list).
- System RAM usage is logged both actual OS/process memory (`psutil.virtual_memory().used`, process RSS) and conceptual optimizer-state RAM bytes (~7.15 GB decimal). GPU logs report bytes/MB decimal decimal MB (driver and tensor allocations) and recommended max bytes.

### Short stability run (smoke test, before verified run)

Command:

```bash
cd grpo-qwen3
../grpo-qwen3/.venv/bin/python run.py train --config configs/short.json
```

Measured smoke-test results (`runs/short_run`, epochs=1, shuffled epoch0 order `[4833, 3620]`):

- **Optimizer update step 1, epoch 0, row 4833:** rewards `[1,1,0,1]`, mean reward `0.75`, std `0.5`, advantages `[0.4999000199960008, 0.4999000199960008, -1.4997000599880024, 0.4999000199960008]`; objective loss `-0.010063443332910538`; gradient norm raw `6.866734614054847`, clipped to ≈`1.0`, clip coefficient `0.14562962691947526`; `params_with_grad=310`, gradient finite/nonzero. Generation `106.13 s` / `914` tokens, scoring `15.523 s` / `914` tokens, optimizer update `21.729 s`; window GPU driver peak `6,972.1088 MB`, current peak `2,463.334656 MB`.
- **Next group, epoch 0, row 3620:** rewards `[0,0,0,0]`, mean `0`, std `0`, advantages `[0,0,0,0]`; gradients absent (`params_with_grad=0`, loss `0.0`) → logged as `optimizer_update_skipped`, optimizer step stays `1`, cumulative skipped zero-gradient updates increments to `1`. Generation only: `452` tokens in `43.913 s`, no scoring/optimizer time.
- Final cumulative summary: `optimizer_steps=1`, `optimizer_updates=1`, `skipped_zero_gradient_updates=1`, completed questions/groups/completions `2/2/8`; reward sum `3.0`, correct completions `3`, mean reward / correct reward rate `0.375`; generated tokens `1,366`, scored tokens `914`; cumulative loss sum `-0.010063443332910538`, mean loss per optimizer update `-0.010063443332910538`; cumulative generation `150.044 s` (throughput `9.104 tokens/s`), scoring `15.523 s` (`58.880 tokens/s`), optimizer `21.729 s`, training `187.296 s`, checkpoint `53.866 s`, total run time `241.162 s`, optimizer updates/s `0.0460`.
- Numerical stability and memory: weights finite `true`; start/final FP32 master and BF16 policy finite and BF16 policy matches quantized FP32 master for all parameters; trainable parameters `310` tensors / `596,049,920` parameters; gradient checkpointing enabled (`use_reentrant=False`), microbatch `1`, group size `4`, gradient accumulation steps `4`. Cumulative GPU peaks: current `2,463.334656 MB`, driver `6,972.1088 MB` vs recommended `8,573.157376 MB` → `within_vram_limit=true`. Peak RAM used `19,867,922,432` bytes (~19.87 GB, `57.823%`), process RSS peak `10,557,456,384` bytes (~10.56 GB), conceptual optimizer-state RAM `7,152,599,040` bytes (~7.153 GB), policy GPU weights `1,192,099,840` bytes (~1.192 GB).
- Checkpoint behavior: the fresh periodic checkpoint `step_000001` was saved after optimizer update step 1 (epoch0, `next_position=1`, `is_final=false`) in `53.865 s`, total checkpoint size ~`8.36 GB` (`optimizer_state.pt` `7,152,894,075` bytes, model/tokenizer files `1,208,018,902` bytes, trainer_state `2,761` bytes). Because the second group was skipped, the optimizer step count stayed `1`; finalization **reused** that same validated checkpoint directory (`save_time≈0.001 s`, `reused_existing=true`) and wrote `trainer_state.json` with `epoch=1`, `next_position=0`, `optimizer_steps=1`, `is_final=true`. No `step_000002` directory exists. Hence the smoke run performed **1 AdamW optimizer update and skipped 1 zero-gradient update**, not 2 updates — the earlier README claim was stale.

### Checkpoint-resumption instructions

Checkpoints are saved at optimizer-update boundaries, with policy BF16 safetensors weights, tokenizer files, CPU FP32 `optimizer_state.pt` (master weights + Adam moments + step count) and `trainer_state.json` (epoch, `next_position`, optimizer step, pending gradient accumulation, cumulative counters, flags). Resume from a periodic mid-run checkpoint or continue a completed checkpoint for additional epochs:

```bash
cd grpo-qwen3
# Resume the verified run from its periodic mid-run checkpoint (optimizer step 2)
../grpo-qwen3/.venv/bin/python run.py train \
  --config configs/verified.json \
  --resume-from runs/verified_run/checkpoints/step_000002 \
  --epochs 2 \
  --output-dir runs/verified_resume

# Resume the smoke-test completed checkpoint for an additional epoch
# (its trainer_state is epoch=1, next_position=0, is_final=true; epochs override 2 continues epoch 1)
../grpo-qwen3/.venv/bin/python run.py train \
  --config configs/short.json \
  --resume-from runs/short_run/checkpoints/step_000001 \
  --epochs 2 \
  --output-dir runs/short_resume

# Resume from any saved checkpoint directory (replace path once a checkpoint exists)
../grpo-qwen3/.venv/bin/python run.py train \
  --config configs/full.json \
  --resume-from runs/full/checkpoints/step_XXXXXX \
  --epochs 2 \
  --output-dir runs/full_resume

# Or override lr / optimizer-step limit / output dir
../grpo-qwen3/.venv/bin/python run.py train \
  --config configs/full.json \
  --resume-from runs/full/checkpoints/step_XXXXXX \
  --lr 1e-5 --max-optimizer-steps 120 --output-dir runs/full_resume
```

How resume works:

- Loads policy BF16 model from checkpoint directory (`config.json` + safetensors weights) with base tokenizer (`configs.model_name` cached tokenizer; checkpoint tokenizer files are also saved for eval).
- Loads `optimizer_state.pt` CPU FP32 master weights + Adam moments into `OffloadedAdamW`, restores optimizer `step_count`; validates shapes/names and trainer_state optimizer_step consistency.
- Loads `trainer_state.json` epoch/next_position and cumulative counters/peaks/timing history. `pending_gradient_accumulation` must be 0 because checkpoints are only saved at optimizer-update boundaries; gradients are reset to None after each optimizer update.
- Reconstructs deterministic epoch order and prompt cache from config seed/subset/explicit indices; completion generation seeds are deterministic `seed + epoch*100003 + train_idx*1009 + completion_index`; resume continues the remaining positions in the current epoch then subsequent epochs.
- Current resume config controls optimizer hyperparameters (lr/betas/eps/weight_decay/chunk_size) while moments/master/step_count restored; checkpoint optimizer state file is loaded with `torch.load(weights_only=True)` CPU.
- Periodic checkpoint saves write fresh policy/tokenizer/optimizer artifacts and a non-final trainer_state at an optimizer-update boundary. Final checkpoint reuse: if the final optimizer-step directory already exists with valid policy/optimizer/trainer_state at that step, finalization updates trainer_state (`is_final=True`, cumulative counters, epoch/position) without rewriting weights (`fresh_save=false`, `reused_existing=true`); otherwise writes a fresh final checkpoint. When periodic and final checkpoints share the same optimizer step directory, finalization overwrites that directory's trainer_state from the periodic mid-run state to the final state.
- Resume metrics/samples append to `metrics.jsonl`/`training_samples.jsonl` in the resume output directory, cumulative counters include restored checkpoint history plus resumed progress. `summary.json` reports `resumed_from`, cumulative totals, optimizer step count, consistency checks.
- A completed checkpoint has trainer_state `epoch=cfg.epochs`, `next_position=0`, `is_final=true`. Resuming it with the same epochs limit produces no additional training epochs; override `--epochs` to a larger value (e.g. `--epochs 2` for the smoke checkpoint at epoch1) to continue additional epochs. A periodic mid-run checkpoint has `is_final=false`, a mid-run epoch/position and pending gradient accumulation `0`; resuming with `--epochs` greater than the state epoch continues remaining positions then subsequent epochs.

### Measured checkpoint-resumption verification results

1. **Completed smoke checkpoint continued for an extra epoch** (`runs/short_resume`, command above):
   - Restored optimizer step_count `1` and trainer_state epoch `1`, `next_position=0`, pending `0`, `is_final=true`; policy/master consistency passed at resume start.
   - Continued epoch 1 in deterministic order `[4833, 3620]`:
     - epoch 1 row4833: rewards `[1,0,0,0]`, mean `0.25`, std `0.5`; loss `0.02633768320083618`, gradient raw `7.721618442585924`, clip_coef `0.1295065286423265`, `params_with_grad=310` → optimizer update **step 2** (`18.56 s`), checkpoint `step_000002` saved fresh at epoch1 `next_position=1`, `is_final=false`, pending `0` (`45.18 s`, retained).
     - epoch 1 row3620: rewards `[1,0,1,1]`, mean `0.75`, std `0.5`; loss `0.03290994465351105`, gradient raw `7.043259884246479`, clip_coef `0.14197971059346232`, `params_with_grad=310` → optimizer update **step 3** (`13.57 s`).
   - Summary: `optimizer_steps=3`, `optimizer_updates=3`, `skipped_zero_gradient_updates=1` (restored from smoke history), completed questions/groups/completions `4/4/16`; reward sum `7.0`, correct `7`, mean reward / correct rate `0.4375`; generated tokens `3,440`, scored tokens `2,988`; cumulative loss sum `0.04918418452143669`, mean loss per optimizer update `0.01639472817381223`; cumulative total run time `565.486 s`; peak GPU driver `6,972.1088 MB` (within limit `true`), peak current `2,463.334656 MB`, peak RAM `57.823%`, process RSS peak `10,934,394,880` bytes (~10.93 GB); weights finite and start/final policy/master consistency all true. Final checkpoint `step_000003` trainer_state: epoch `2`, `next_position=0`, optimizer_step `3`, pending `0`, `is_final=true`, completed questions `4`.
   - This resumed summary matches uninterrupted epoch-1 continuation metrics from the smoke policy (optimizer steps 3, questions 4, rewards/loss/tokens identical), proving counters restored and new epoch processed correctly.

2. **Verified mid-run checkpoint resume** (`runs/verified_resume`, command above):
   - Periodic checkpoint `runs/verified_run/checkpoints/step_000001` trainer_state: epoch `0`, `next_position=1`, optimizer_step `1`, pending gradient accumulation `0`, `is_final=false`, completed questions `1`; cumulative loss `-0.017593052238225937`, reward sum `1.0`, generated/scored tokens `616`, skipped updates `0`. It contains policy + optimizer state after optimizer update step 1.
   - Resume restored optimizer state at step 1 (policy/master consistency passed at resume start), continued the remaining epoch0 position1 row4833: rewards `[1,1,0,1]`, mean `0.75`, std `0.5`, advantages `[0.4999000199960008,0.4999000199960008,-1.4997000599880024,0.4999000199960008]`; loss `-0.025237977504730225`, gradient raw `8.188447949819569`, clipped ≈`1.0`, clip_coef `0.12212326513254722`, `params_with_grad=310` → optimizer update **step 2** (`20.3223 s` update time, generation `80.8371 s`, scoring `9.9356 s`, 889 response tokens generated/scored). Deterministic rewards/tokens/loss/grad norm match uninterrupted final update.
   - Periodic checkpoint `step_000002` saved fresh at epoch0 `next_position=2`, `is_final=false`, pending `0` (`50.8341 s`, cumulative checkpoint `89.5695 s`, retained step2). Finalization reused validated `step_000002` directory (`fresh_save=false`, `reused_existing=true`, `0.0010 s`, cumulative checkpoint `89.5705 s`) and wrote final trainer_state epoch `1`, `next_position=0`, optimizer_step `2`, pending `0`, `is_final=true`, completed questions `2`, cumulative loss `-0.04283102974295616`, reward sum `4.0`, tokens `1505` generated/scored, skipped `0`.
   - Resume summary: `optimizer_steps=2`, `optimizer_updates=2`, skipped zero-gradient updates `0`, completed questions/groups/completions `2/2/8`; reward sum `4.0`, correct `4`, mean reward / correct rate `0.5`; generated tokens `1,505`, scored tokens `1,505`; cumulative loss sum `-0.04283102974295616`, mean loss per optimizer update `-0.02141551487147808`; cumulative generation `139.5247 s` (`10.787 tokens/s`), scoring `18.2756 s` (`82.350 tokens/s`), optimizer updates `35.6084 s` (`0.0562 updates/s`), training phases `193.4087 s`, checkpoint saves `89.5705 s`, cumulative total run time `282.9793 s`. Timing differs from uninterrupted timing (`169.0685 s` training, `82.5130 s` checkpoint, `251.5816 s` total) due resume loading optimizer state/replaying epoch; deterministic counters and final artifacts match uninterrupted training exactly. Peak GPU driver memory during resume `6,315,057,152` bytes (`6,315.057152 MB`) vs recommended `8,573,157,376` bytes (`8,573.157376 MB`) → `within_vram_limit=true`; peak current `2,423,783,680` bytes (`2,423.78368 MB`); peak RAM `19,337,179,136` bytes (~19.34 GB, `56.2786%`), process RSS peak `10,682,638,336` bytes (~10.68 GB); weights finite and start/final policy/master consistency all true.
   - Resume metrics contain only resumed events (optimizer update step2, periodic checkpoint step2, final reuse checkpoint event) while cumulative counters restore checkpoint step1 history plus resumed progress.

3. **Automated resume equivalence verifier** (`verify_resume.py`):

```bash
cd grpo-qwen3
../grpo-qwen3/.venv/bin/python verify_resume.py \
  --uninterrupted runs/verified_run \
  --resumed runs/verified_resume \
  --output verify_resume_results.json
```

All checks passed (`all_checks_passed=true`, `failures=[]`):

- Final policy weights byte-for-byte identical: `model.safetensors` SHA256 `6ec686d480140e79fd92745dba48da27f57cfd98b5293975a3b831f790485cf5` on both `runs/verified_run/checkpoints/step_000002` and `runs/verified_resume/checkpoints/step_000002`, size `1,192,135,096` bytes.
- Final optimizer state byte-for-byte identical: `optimizer_state.pt` SHA256 `0bb29584fbab8f575eb1ccc40590e200b5dce2048f8108dd8d427462333e6058` on both final checkpoints, size `7,152,894,075` bytes.
- Trainer_state final flags/pending accumulation checks passed (`is_final=true`, pending gradient accumulation `0`, optimizer_step matches optimizer state `2`, epoch complete `1`/position `0`).
- Deterministic cumulative trainer_state fields and summary fields equal between uninterrupted and resumed runs (optimizer steps 2, skipped 0, questions/groups/completions 2/2/8, reward sum 4, correct 4, generated/scored tokens 1,505, cumulative loss sum `-0.04283102974295616`, trainable parameter count 310 / numel 596,049,920).
- Stability checks passed for both runs (weights finite, within VRAM limit, final policy BF16 matches quantized FP32 master, start policy/master match).

## Verified GRPO run results

`configs/verified.json` was executed uninterrupted on the GSM8K subset of two train rows (`3620`, `4833`) × 1 epoch, with all full-parameter GRPO mechanics enabled (BF16 policy weights/gradients on AMD/MPS, CPU FP32 master weights + Adam moments, gradient checkpointing, microbatch=1 sequential completions, 4 completions per question, gradient accumulation K=4, no LoRA/adapters/quantization, KL penalty disabled). Deterministic seed42 shuffle of explicit initial list `[4833, 3620]` yields epoch0 order `[3620, 4833]`:

| Optimizer update | Epoch / position | Train row | Rewards | Mean / std reward | Advantages | Loss objective | Grad norm raw → clipped | Clip coef | params_with_grad |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0 / 0 | 3620 | `[0,0,0,1]` | `0.25` / `0.5` | `[-0.4999000199960008,-0.4999000199960008,-0.4999000199960008,1.4997000599880024]` | `-0.017593052238225937` | `5.823962288463024` → ≈`1.0` | `0.17170440852283297` | 310 |
| 2 | 0 / 1 | 4833 | `[1,1,0,1]` | `0.75` / `0.5` | `[0.4999000199960008,0.4999000199960008,-1.4997000599880024,0.4999000199960008]` | `-0.025237977504730225` | `8.188447949819569` → ≈`1.0` | `0.12212326513254722` | 310 |

- All gradients were finite/nonzero; both optimizer updates updated all **310 trainable tensors / 596,049,920 parameters** (BF16 policy updated from quantized FP32 master in bounded chunks; optimizer state never stored on GPU). Timings: optimizer update times `15.286 s`, `18.229 s`; generation/scoring times per update: (58.688 s / 8.340 s, 616 tokens generated/scored), (62.981 s / 5.544 s, 889 tokens generated/scored); window GPU driver peaks `6,315.057 MB` / `6,336.516 MB`, current peaks `2,400.125 MB` (`2,399.404` / `2,400.125 MB`).
- Checkpoints: periodic mid-run checkpoint `step_000001` saved fresh after optimizer update 1 (`epoch0`, `next_position=1`, `is_final=false`, pending gradient accumulation `0`, completed questions `1`) in `38.735 s` (optimizer state file `7,152,894,075` bytes, model/tokenizer files `1,208,018,902` bytes, trainer_state `2,766` bytes, total ≈`8.36 GB`, retained). Periodic checkpoint `step_000002` saved fresh after optimizer update 2 (`epoch0`, `next_position=2`, `is_final=false`, pending `0`, completed questions `2`) in `43.777 s` (cumulative checkpoint time `82.512 s`, retained with step1). Final checkpoint reused validated `step_000002` directory (`fresh_save=false`, `reused_existing=true`, `0.000823 s`, cumulative checkpoint time `82.513 s`) and wrote final trainer_state epoch `1`, `next_position=0`, optimizer_step `2`, pending `0`, `is_final=true`, completed questions `2`, cumulative loss `-0.04283102974295616`, reward sum `4.0`, tokens `1505`, skipped `0`. Checkpoint retention `keep_checkpoints=2` retained mid-run `step_000001` and final `step_000002` (both in `runs/verified_run/checkpoints`). Final checkpoint path: `runs/verified_run/checkpoints/step_000002`; trainer_state path: `runs/verified_run/checkpoints/step_000002/trainer_state.json`.
- Cumulative summary: `optimizer_steps=2`, `optimizer_updates=2`, `skipped_zero_gradient_updates=0`, completed questions/groups/completions `2/2/8`; reward sum `4.0`, correct completions `4`, mean reward / correct reward rate `0.5`; generated tokens `1,505`, scored tokens `1,505`; cumulative loss sum `-0.04283102974295616`, mean loss per optimizer update `-0.02141551487147808`.
- Runtime/throughput: cumulative generation `121.669 s` (`12.370 tokens/s`), scoring `13.884 s` (`108.395 tokens/s`), optimizer updates `33.515 s` (`0.0597 updates/s`), training phases `169.069 s`, checkpoint saves `82.513 s`, cumulative total run time `251.582 s`.
- Memory/stability: cumulative peak GPU driver memory `6,336,516,096` bytes (`6,336.516096 MB`) vs recommended `8,573,157,376` bytes (`8,573.157376 MB`) → `within_vram_limit=true` (~`2,236.64 MB` headroom); peak GPU current `2,400,125,184` bytes (`2,400.125184 MB`); peak RAM used `19,337,179,136` bytes (~19.34 GB, `56.2786%`), process RSS peak `10,699,526,144` bytes (~10.70 GB); conceptual optimizer-state RAM `7,152,599,040` bytes (`7.15259904 GB`), policy GPU weights `1,192,099,840` bytes (`1.19209984 GB`).
- Numerical verification: `weights_finite=true`; final FP32 master and BF16 policy finite and BF16 policy matches quantized FP32 master for every parameter (`final_policy_master_consistency` all true); start consistency also all true; gradient checkpointing enabled (`use_reentrant=False`), microbatch `1`, group `4`, gradient accumulation `4`, stopped_by_max_optimizer_steps false.
- Artifact paths: metrics `runs/verified_run/metrics.jsonl`, training samples `runs/verified_run/training_samples.jsonl`, summary `runs/verified_run/summary.json`, stdout `runs/verified_train_stdout.log`. Resume artifacts: metrics `runs/verified_resume/metrics.jsonl`, samples `runs/verified_resume/training_samples.jsonl`, summary `runs/verified_resume/summary.json`, stdout `runs/verified_resume_train_stdout.log`, verification `verify_resume_results.json`, verifier stdout `verify_resume_stdout.log`.
- **Numerical precision/stability note:** A longer epochs=2 probe with final checkpoint at optimizer step4 was observed to degenerate generation: BF16 policy quantization rounding noise accumulated from tiny FP32 master updates with `lr=1e-5` and was amplified through the residual layers, suppressing EOS (baseline row0 EOS logit 24.375 → trained-probe 4.219, rank/probability collapsed; responses truncated at 1024 tokens and repeated final answers). That probe was superseded and removed. The measured verified epochs=1 run ends at optimizer step2 checkpoint, retains healthy EOS behavior (all training completions `found_eos=true`; diagnostic generation has normal EOS and baseline-like lengths), and is the checkpoint evaluated post-training. For larger/longer full-parameter runs, monitor checkpoint generation/eval stability; higher LR or quantization-aware/stochastic rounding may be needed to make RL gradient signal dominate BF16 rounding noise.

### Evaluation after training

```bash
cd grpo-qwen3
../grpo-qwen3/.venv/bin/python run.py evaluate \
  --config configs/verified.json \
  --model-path runs/verified_run/checkpoints/step_000002 \
  --output-dir runs/trained_eval
```

Because the checkpoint directory also includes tokenizer files saved by trainer, evaluator loads model/tokenizer from checkpoint; evaluation settings come from the same config fields (`eval_enable_thinking=false`, `eval_do_sample=true`, temp 0.7, top_p 0.8, top_k 20, min_p 0, max_new_tokens 1024, batch16, deterministic seed `12345+batch_index`, reward_mode `final_numeric`) identical to baseline evaluation. Predictions/results are saved in `runs/trained_eval/results.json`, `predictions.jsonl`, `eval_log.jsonl`, and stdout `runs/trained_eval/eval_stdout.log`. This post-training evaluation was executed on final checkpoint `runs/verified_run/checkpoints/step_000002` on the full **1,319 GSM8K test questions**:

- **Post-training primary pass@1 (final-answer numeric rule):** `742 / 1,319 = 0.5625473843821076` (**56.25%**). Baseline was `761 / 1,319 = 0.5769522365428355` (**57.70%**); delta **-19 correct questions** (`-1.4405` percentage points absolute, about `-2.49%` relative to baseline pass@1).
- Post-training strict-format diagnostic pass@1 (`strict_after_hash`): `642 / 1,319 = 0.48673237300985595` (**48.67%**) vs baseline `495 / 1,319 = 37.53%` diagnostic (`+147`, diagnostic formatting improvement); the primary final-numeric pass@1 decreased modestly.
- Generated response tokens: `259,909`, average `197.05` tokens/question (baseline `230,673`, avg `174.88`); truncated responses `7` (baseline `1`), no final numerical answer `5` (baseline `3`).
- Total generation time `8,281.83 s`, total evaluation wall time `8,288.54 s` (~`2h18min`), average throughput `31.383 tokens/s` (baseline generation `7,613.62 s`, wall `7,620.80 s`, throughput `30.297 tokens/s`).
- Peak GPU current memory `1,199,900,928` bytes (~1,199.90 MB); peak GPU driver memory `6,708,953,088` bytes (`6,708.953088 MB`), below recommended `8,573,157,376` bytes (`8,573.157376 MB`) → `within_vram_limit=true` (~1,864.20 MB headroom).
- Peak system RAM used `19,067,367,424` bytes (~19.07 GB, `55.4933%`); predictions count `1,319`, correct numeric `742`, strict format `642`, batch logs `83`, batch token sum `259,909` (consistent with results/predictions files).
- Artifacts: `runs/trained_eval/results.json`, `runs/trained_eval/predictions.jsonl`, `runs/trained_eval/eval_log.jsonl`, `runs/trained_eval/eval_stdout.log`.
- Post-training evaluation was stable in memory/numerics (EOS behavior healthy, normal truncation count7, finite weights/policy/master consistency verified before saving checkpoint); primary pass@1 modestly lower than baseline while strict-format diagnostic improved, reflecting small BF16 quantization-noise perturbations rather than RL accuracy improvement on the tiny two-question subset.

### Runtime feasibility on this hardware

- Inference/evaluation on AMD/MPS with batch16 official non-thinking settings stays below the 8 GB recommended limit in measured baseline: all 1,319 test questions took generation `7,613.62 s`, evaluation wall time `7,620.80 s` (~2.12 hours), average throughput `30.2974 tokens/s`, peak GPU driver memory `6,675.36 MB` (`within_vram_limit=true`). Batch 24/32 exceeded the 8 GB limit on this machine, so batch16 is kept. Evaluation memory/time scales with response lengths; verify each checkpoint eval stays under VRAM limit.
- Sequential training generation measured cumulative throughput `12.370 tokens/s` in verified epochs=1 run and `9.104 tokens/s` in smoke run; gradient-checkpointed scoring measured `108.395 tokens/s` verified run and `58.880 tokens/s` smoke run. Optimizer updates measured average ~`16.76 s` each across 2 verified updates (`33.515 s` total), and `21.73 s` smoke update; optimizer state lives in ~`7.153 GB` system RAM, policy ~`1.192 GB` GPU memory.
- Verified measured training subset (`configs/verified.json`, 2 rows × 1 epoch = 2 questions / 8 completions, 2 optimizer updates) measured cumulative training phases `169.069 s`, checkpoint saves `82.513 s`, cumulative total run time `251.582 s` (~4.2 minutes excluding evaluation). Peak GPU driver memory `6,336.52 MB` (`within_vram_limit=true`), peak current `2,400.13 MB`, peak RAM `56.28%` (`19.337 GB`), process RSS peak `10.699 GB`, all weights finite, every optimizer update updated all 310 tensors /596,049,920 parameters. Resume run measured total `282.979 s`, peak GPU driver `6,315.06 MB` below recommended `8,573.16 MB`, peak current `2,423.78 MB`, peak RAM `56.28%`; resumed final policy and optimizer artifacts byte-for-byte identical to uninterrupted final checkpoint (verified by `verify_resume.py`).
- Smoke run (`configs/short.json`, epochs=1) measured 2 questions / 8 completions, **1 optimizer update** and **1 skipped zero-gradient update**, cumulative training time `187.296 s`, checkpoint save `53.866 s`, total `241.162 s`, peak GPU driver `6,972.11 MB` (`within_vram_limit=true`), weights finite. Its periodic checkpoint `step_000001` was reused as final; resume with `--epochs 2` produced optimizer steps 2 and 3 with cumulative counters matching uninterrupted epoch continuation.
- `configs/full.json` is the larger configuration (100 train rows ×1 epoch, deterministic seed42 subset, checkpoint every 50 optimizer steps). It was not executed here due runtime; rough planning from measured sequential throughput (~9–12 tokens/s generation) suggests ~100 questions × ~60–120 s generation ≈ 2–3 hours generation plus optimizer/scoring tens seconds per question and checkpoint saves (~40–50 s each at configured periodic steps), likely several hours training plus post-training evaluation. Full 1,319-question evaluation measured `7,620.80 s` (~2h7min) baseline and `8,288.54 s` (~2h18.5min) on the trained checkpoint step2, both ~2–2.3 hours depending on response lengths. `configs/full.json` uses the same full-parameter GRPO mechanics and configurable hyperparameters.
- One complete epoch over the entire official **7,473-question** train split at four sequential completions/question would be much longer (roughly hundreds of hours at observed sequential decode throughput: scaled from ~60–120 s generation/question ×4 completions×7,473 ≈ hundreds of hours plus optimizer/scoring/checkpoints). Code supports all 7,473 examples when `train_indices` omitted and `max_train_examples` omitted/set7473; runtime must be planned accordingly on this hardware. Verified measured subset is explicit `train_indices=[4833,3620]`, epochs=1, checkpoint_every_steps=1, final checkpoint optimizer step2.
- Precision caveat: BF16 policy quantization of FP32 master updates with tiny LR can produce quantization-rounding noise amplified through residual layers; the epochs=2 probe reached optimizer step4 and degenerated EOS behavior, while verified epochs=1 checkpoint step2 stayed healthy and scored in post-training evaluation. Longer runs should monitor checkpoint eval/generation behavior and choose LR/quantization-aware strategies accordingly.

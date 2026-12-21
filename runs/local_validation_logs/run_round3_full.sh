#!/bin/bash
# Round-3: full 128-question GRPO run (FP16x128, MPS reference), then
# sequential greedy evaluation of the base model and every retained snapshot
# to produce performance-over-steps. Failures recorded; evals skip missing dirs.
cd /Users/mendeza/121724-dsh-env-test/grpo-qwen3 || exit 1
LOGS=runs/local_validation_logs
STATUS=$LOGS/round3_status.txt
: > "$STATUS"
CFG=configs/stability_v2_full_local.json

precheck() {
  echo "----- PRECHECK $(date '+%F %T') -----"
  echo "[disk] $(df -h /System/Volumes/Data | tail -1)"
  echo "[mem]  $(memory_pressure 2>/dev/null | tail -1)"
}

run_step() {
  local name="$1"; shift
  precheck
  echo "===== START $name $(date '+%F %T') ====="
  "$@" > "$LOGS/${name}.log" 2>&1
  local code=$?
  echo "===== FINISH $name exit=$code $(date '+%F %T') ====="
  echo "$name exit_code=$code" >> "$STATUS"
}

run_step train_full_v2 .venv/bin/python run.py train --config "$CFG" --output-dir runs/v2_full_local

# Baseline (step 0): base model, greedy validation subset.
run_step eval_step00 .venv/bin/python run.py evaluate --config "$CFG" \
  --output-dir runs/v2_full_eval_step00 --greedy --split validation --max-examples 32

# Light model snapshots (every 5 steps).
for d in runs/v2_full_local/model_checkpoints/step_*; do
  [ -d "$d" ] || continue
  step=$(basename "$d"); step=${step#step_}; step=$((10#$step))
  run_step "eval_step$(printf %02d $step)" .venv/bin/python run.py evaluate --config "$CFG" \
    --model-path "$d" --output-dir "runs/v2_full_eval_step$(printf %02d $step)" \
    --greedy --split validation --max-examples 32
done

# Full resumable checkpoints, skipping steps already covered by a light snapshot.
for d in runs/v2_full_local/checkpoints/step_*; do
  [ -d "$d" ] || continue
  step=$(basename "$d"); step=${step#step_}; step=$((10#$step))
  light="runs/v2_full_local/model_checkpoints/step_$(printf %06d $step)"
  if [ ! -d "$light" ]; then
    run_step "eval_step$(printf %02d $step)_full" .venv/bin/python run.py evaluate --config "$CFG" \
      --model-path "$d" --output-dir "runs/v2_full_eval_step$(printf %02d $step)_full" \
      --greedy --split validation --max-examples 32
  fi
done

echo "ROUND3_ALL_DONE"
cat "$STATUS"
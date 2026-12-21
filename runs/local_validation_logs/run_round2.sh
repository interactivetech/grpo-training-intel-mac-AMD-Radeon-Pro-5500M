#!/bin/bash
# Round-2 validation pipeline: tests, verify, fp32 b1 smoke, fp16 b1 smoke.
# Sequential; failures recorded, pipeline continues.
cd /Users/mendeza/121724-dsh-env-test/grpo-qwen3 || exit 1
LOGS=runs/local_validation_logs
STATUS=$LOGS/round2_status.txt
: > "$STATUS"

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

run_step unittest_round2 .venv/bin/python -m unittest discover -s tests -v
run_step verify_round2 .venv/bin/python run.py verify
run_step smoke_v2_fixed_fp32_b1 .venv/bin/python run.py train --config configs/stability_smoke.json --output-dir runs/v2_fixed_fp32_b1 --dtype float32 --generation-batch-size 1 --lr 1e-6
run_step smoke_v2_fixed_fp16_b1 .venv/bin/python run.py train --config configs/stability_smoke.json --output-dir runs/v2_fixed_fp16_b1 --dtype float16 --loss-scale 128 --generation-batch-size 1 --lr 1e-6

echo "ROUND2_ALL_DONE"
cat "$STATUS"
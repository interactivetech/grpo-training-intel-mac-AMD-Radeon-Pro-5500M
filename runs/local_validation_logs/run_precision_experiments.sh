#!/bin/bash
# Sequential precision experiments with pre-run resource checks.
# Failures are recorded and the script continues with remaining experiments.
cd /Users/mendeza/121724-dsh-env-test/grpo-qwen3 || exit 1
LOGS=runs/local_validation_logs
STATUS=$LOGS/experiment_status.txt
: > "$STATUS"

precheck() {
  echo "----- PRECHECK $(date '+%F %T') -----"
  echo "[disk] $(df -h /System/Volumes/Data | tail -1)"
  echo "[ram]  $(vm_stat | awk '/Pages free/{f=$3} /Pages inactive/{i=$3} END{printf "free+inactive approx %.1f GB\n", (f+i)*16384/1073741824}')"
  echo "[mem pressure] $(memory_pressure 2>/dev/null | tail -1)"
}

run_exp() {
  local name="$1"; shift
  precheck
  echo "===== START $name $(date '+%F %T') ====="
  "$@" > "$LOGS/${name}.log" 2>&1
  local code=$?
  echo "===== FINISH $name exit=$code $(date '+%F %T') ====="
  echo "$name exit_code=$code" >> "$STATUS"
}

run_exp diag_cpu .venv/bin/python run.py diagnose --device cpu --dtype float32 --output-dir runs/diag_cpu --steps 4
run_exp diag_bf16 .venv/bin/python run.py diagnose --device mps --dtype bfloat16 --reference-dir runs/diag_cpu --output-dir runs/diag_bf16 --steps 4
run_exp diag_fp16 .venv/bin/python run.py diagnose --device mps --dtype float16 --loss-scale 128 --reference-dir runs/diag_cpu --output-dir runs/diag_fp16 --steps 4
run_exp diag_fp32 .venv/bin/python run.py diagnose --device mps --dtype float32 --reference-dir runs/diag_cpu --output-dir runs/diag_fp32 --steps 4
run_exp diag_bf16_no_custom_gemm env PYTORCH_MPS_AMD_GEMM=0 .venv/bin/python run.py diagnose --device mps --dtype bfloat16 --reference-dir runs/diag_cpu --output-dir runs/diag_bf16_no_custom_gemm --steps 4

echo "ALL_EXPERIMENTS_DONE"
cat "$STATUS"
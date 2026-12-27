#!/usr/bin/env bash
set -euo pipefail
parent=$1
root=$2
digest=$3
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
run=(.venv/bin/python -m tdmodel.double_collect "$parent" "$root" --expected "$digest")
"${run[@]}" init
pids=()
for worker in 0 1 2 3; do
  "${run[@]}" worker --worker "$worker" >"$root/logs/worker$worker.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if ((status)); then exit 1; fi
"${run[@]}" finish

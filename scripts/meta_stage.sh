#!/usr/bin/env bash
set -euo pipefail
root=$1
expected=$2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
runner=(.venv/bin/python -m tdmodel.meta_collect "$root" "$expected")
"${runner[@]}" init
pids=()
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$((i%2)) "${runner[@]}" targets --worker "$i" > "$root/logs/targets$i.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if ((status)); then exit 1; fi
"${runner[@]}" combine
echo complete

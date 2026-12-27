#!/usr/bin/env bash
set -euo pipefail
root=$1
phase=$2
digest=$3
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
case "$phase" in
  prefix) mkdir "$root/attempts" "$root/checkpoints" ;;
  final) test -s "$root/gate.json" ;;
  *) exit 2 ;;
esac
mkdir "$root/$phase"
pids=()
for worker in {0..7}; do
  CUDA_VISIBLE_DEVICES=$((worker%2)) .venv/bin/python -m tdmodel.simulation_collect \
    "$root" "$phase" "$digest" "$worker" >"$root/logs/$phase-$worker.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
echo "$status" >"$root/logs/$phase.status.log"
exit "$status"

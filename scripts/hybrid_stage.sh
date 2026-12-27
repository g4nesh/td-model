#!/usr/bin/env bash
set -euo pipefail
root=$1
stage=$2
expected=$3
devices=$4
[[ $devices == 1 || $devices == 2 ]] || exit 2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
runner=(.venv/bin/python -m tdmodel.hybrid_collect "$root" "$expected")
extra=()
case "$stage" in
  development) "${runner[@]}" init ;;
  targets) extra=(--lock "${5:?expected model lock digest}") ;;
  *) exit 2 ;;
esac
pids=()
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$((i%devices)) "${runner[@]}" "$stage" --worker "$i" "${extra[@]}" > "$root/logs/$stage$i.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if ((status)); then exit 1; fi
if [[ $stage == development ]]; then
  "${runner[@]}" freeze
else
  "${runner[@]}" combine "${extra[@]}"
fi
echo complete

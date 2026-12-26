#!/usr/bin/env bash
# Run from repository root after both collection shards have completed successfully.
set -euo pipefail
R=${1:?Provide the pilot directory}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
PY=.venv/bin/python
mkdir -p "$R/logs"
for name in inputs collection-audit.json forecast gaps transfer-200-to-400 transfer-flat-to-cosine metrics.json forecast-audit.json
do
  if test -e "$R/$name"; then
    echo "Refusing to overwrite $R/$name" >&2
    exit 1
  fi
done
date -u
"$PY" -m tdmodel.trajectory_panel "$R" --prepare
options=(--plan "$R/plan.json" --input "$R/inputs" --device cuda)
(
  export CUDA_VISIBLE_DEVICES=0
  "$PY" -m tdmodel.trajectory_forecast "${options[@]}" --output "$R/forecast"
  "$PY" -m tdmodel.trajectory_metrics --plan "$R/plan.json" --input "$R/inputs" \
    --predictions "$R/forecast/predictions.jsonl" --output "$R/metrics.json"
) >"$R/logs/primary.log" 2>&1 &
primary=$!
(
  export CUDA_VISIBLE_DEVICES=1
  "$PY" -m tdmodel.trajectory_gaps "${options[@]}" --output "$R/gaps"
  "$PY" - "$R" <<'PY'
from pathlib import Path
import sys
from tdmodel.trajectory_forecast import run
root = Path(sys.argv[1])
for mode, name in (("steps", "transfer-200-to-400"), ("schedule", "transfer-flat-to-cosine")):
    print(run(root / "plan.json", root / "inputs", root / name, "cuda", transfer=mode), flush=True)
PY
) >"$R/logs/secondary.log" 2>&1 &
secondary=$!
error=0
wait "$primary" || error=1
wait "$secondary" || error=1
if ((error)); then
  echo "See primary.log and secondary.log for errors" >&2
  exit 1
fi
"$PY" -m tdmodel.trajectory_audit "$R"
date -u

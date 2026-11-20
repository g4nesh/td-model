#!/usr/bin/env bash
set -euo pipefail
cd /workspace/td-model-20261120
report=reports/gpu-2026-11-20
output=runs/gpu-poc-20261120
finish() { printf '%s\n' "$?" > "$report/session.exit"; }
trap finish EXIT
.venv/bin/python - <<'PY'
import json
from pathlib import Path
r=Path('reports/gpu-2026-11-20')
assert (r/'profile.exit').read_text().strip()=='0'
assert json.loads((r/'signal-review.json').read_text())['decision']=='proceed_with_prespecified_collection'
assert json.loads(Path('runs/gpu-poc-20261120/collection-decision.json').read_text())['status']=='fits'
PY
.venv/bin/python -m tdmodel.gpu_poc collect --output "$output" > "$report/collection.log" 2>&1
.venv/bin/python - <<'PY'
import json
from pathlib import Path
assert json.loads(Path('runs/gpu-poc-20261120/collection-summary.json').read_text())['status']=='collection_completed'
PY
.venv/bin/python -m tdmodel.poc_evaluation split "$output/records.jsonl" "$output/split.json" --collection-decision "$output/collection-decision.json" > "$report/split.log" 2>&1
.venv/bin/python -m tdmodel.poc_evaluation evaluate "$output/records.jsonl" "$output/split.json" "$output/evaluation" > "$report/evaluation.log" 2>&1

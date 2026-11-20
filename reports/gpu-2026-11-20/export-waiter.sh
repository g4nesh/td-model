set -eu
cd /workspace/td-model-20261120
while ! .venv/bin/python - <<'PY'
import json
from pathlib import Path
p=Path('reports/gpu-2026-11-20')
ready=(p/'session.exit').exists() and json.loads((p/'progress.json').read_text()).get('session_exit') is not None
raise SystemExit(0 if ready else 1)
PY
do
  sleep 30
done
set +e
.venv/bin/python /tmp/td-export.py > /tmp/td-export.log 2>&1
status=$?
printf '%s\n' "$status" > /tmp/td-export.exit
exit "$status"

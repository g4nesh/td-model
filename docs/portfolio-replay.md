# Reproduce the portfolio experiment

Start at the repository root. See the [GPU prerequisites](gpu-poc-runbook.md), [shortlist CLI](shortlist.md) and [snapshot procedure](local-handoff.md). Review [A and B](../scripts/portfolio.md), [C and D](../scripts/portfolio_transfer.md), the [locked follow-up](../scripts/portfolio_followup.md), [E](../scripts/portfolio_grid.md) and [F](../scripts/portfolio_cross.md). The six letters identify distinct tests. Within a test the four learning rates share starting weights and batches. One seed contributes one menu per grid. E reuses each seed across two grids. Paired seeds do not count as independent settings.

## Replay without GPUs

Use the private release and the repository's normal handoff to restore the raw files. Replaying from the root uses the same paths as the saved hashes. The audit validates each full-state checkpoint digest without loading a pickle, then checks chronology, source, parent, configuration, manifest, CUDA endpoint replay receipts, measurements and rankings. Reuse the original numerical environment for bitwise reproducibility of historical replays. The scripts protect existing outputs against a different recomputation. To inspect a numerical discrepancy write to a new report directory.

```sh
R=runs/portfolio-2026-12-27
D=reports/portfolio-2026-12-27
.venv/bin/python -m scripts.portfolio_text --verify-only
.venv/bin/python -m scripts.long_text --verify-only
.venv/bin/python -m scripts.portfolio_audit "$R" "$D" A B C D E F
.venv/bin/python -m scripts.portfolio_paths "$D" A B C D
.venv/bin/python -m scripts.portfolio_grid --score-paths "$D"
.venv/bin/python -m scripts.portfolio_followup --score-paths "$D"
.venv/bin/python -m scripts.portfolio_followup "$D"
.venv/bin/python -m scripts.portfolio_explorer "$D"
.venv/bin/python -m scripts.portfolio_reuse "$D"
.venv/bin/python -m scripts.portfolio_anchors "$D"
```

The original F collection script omitted the trajectory import in its optional local scoring function. The follow-up command supplies that binding while scoring. This reproduces the saved F path file without altering the sealed training source, issuing new predictions or refitting on outcomes. The last two commands reproduce the exploratory [second-seed comparison](../scripts/portfolio_reuse.md) and the subsequent direct-pair controls.

From just the checked-in reports, skip corpus verification and the raw audit. The tables, paths, budget replay and local HTML explorer can be reproduced using the tracked files. To recompute individual tables use `python -m scripts.portfolio_analysis "$D"/{A,B,C,D,E,F}` in Bash. See [paper instructions](../paper/README.md) for typesetting.

## Replicate on a new trajectory pod

Use an existing approved two-device CUDA environment. Work in an isolated checkout without old run folders. Preserve the original fit and historical reports. Install project dependencies in the project virtual environment following the GPU runbook. Restore the earlier War and Peace data for the short preflight. For the six new corpora use the exact snapshot or run `python -m scripts.portfolio_text` and `python -m scripts.long_text` with the published editions available. Every download and split must match the source hashes. Only the training subset and validation bytes enter training. The dedicated dense test function opens the test partition after completion.

The following Bash recipe combines the original launches. It creates an independent run directory. A replication of the same seeds tests reproducibility. Use new panels with distinct identifiers and frozen source bindings for further discovery.

```bash
set -euo pipefail
source .venv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
R=runs/portfolio-reproduction
test ! -e "$R"
mkdir -p "$R/logs"
for gpu in 0 1; do
    export CUDA_VISIBLE_DEVICES="$gpu"
    python -m pytest tests/test_branching.py tests/test_gap_engine.py tests/test_transfer_engine.py -o addopts='' -q
    python -m scripts.gap_preflight "$R/preflight/$gpu"
done
unset CUDA_VISIBLE_DEVICES
python -m pytest tests/test_portfolio*.py -o addopts='' -q
for s in A B C D E F; do
    if [[ "$s" == C ]]; then
        export CUBLAS_WORKSPACE_CONFIG=:4096:8
        for gpu in 0 1; do
            CUDA_VISIBLE_DEVICES="$gpu" python - "$R" <<'PY'
from pathlib import Path
import os, sys
from scripts import gap_preflight as p
from tdmodel import portfolio_engine as engine
root = Path(sys.argv[1])/"transfer-profile"/os.environ["CUDA_VISIBLE_DEVICES"]
root.mkdir(parents=True)
p.se = engine
data, meta = p.load_data("war")
for arch in engine.ARCH:
    p.profile(root, arch, 128, data, meta)
PY
        done
    fi
    case "$s" in
        A|B) python -u -m scripts.portfolio_run "$R" "$s" ;;
        C|D) python -u -m scripts.portfolio_transfer "$R" "$s" ;;
        E) python -u -m scripts.portfolio_grid "$R" ;;
        F) python -u -m scripts.portfolio_cross "$R" ;;
    esac
    find "$R/$s" -type f -print0 | sort -z | xargs -0 sha256sum > "$R/$s.sha256"
done
python -m scripts.portfolio_audit "$R" reports/portfolio-reproduction A B C D E F
```

See the [telemetry protocol](../scripts/portfolio_telemetry.md) to replay the separate A/B fit and C/D/E tests. The original A–D path summary remains separate from the E and F path files. The [secondary selection record](../reports/portfolio-2026-12-27/selection.md) makes the pre-F comparison explicit.

The training workers stop on failed wave checks. Retain incomplete attempts with their original paths, logs and timing. A launcher refusing to reuse an existing folder prevents a silent second attempt from replacing one with different outcomes. Byte-level test scores use non-overlapping 64-target windows. Their role is to check the deployment selected by validation after a shortlist. They are never inputs to training, forecast fitting or the rate choice.

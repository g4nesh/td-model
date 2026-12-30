"""Build a private, reproducible upload of only the Transformer pilot inputs."""
from __future__ import annotations

import argparse
import hashlib
import io
from pathlib import Path
import subprocess
import sys
import zipfile

# Includes the transitively imported pilot modules used by scale_transport.
MODULES = {
    "scripts": """agent_bank agent_qwen agent_search agent_select agent_snapshot agent_text
        agent_train agent_weights double_results experiment_archive exposure_select
        factor_policy factor_queue factor_text gap_collect gap_data gap_gate gap_qwen
        gap_version hybrid_adaptive hybrid_progress hybrid_results hybrid_shift_sensitivity
        long_text overnight_cv overnight_dev overnight_fit overnight_learn overnight_policy
        overnight_stats overnight_stop overnight_text overnight_transport portfolio_text regret_estimators
        retrieval_fast retrieval_policies
        scale_controls scale_kernel scale_plan scale_policy scale_queue scale_text
        scale_transport shortlist simulate_prefix simulation_clock simulation_frontier
        simulation_local simulation_results transfer_data transfer_qwen transition_recheck
        transition_results verify_architecture_study verify_meta verify_transition""",
    "tdmodel": """__init__ architecture_collect architecture_models branching double_collect
        double_horizon gap_engine gap_forecast horizon_collect horizon_metrics hybrid_engine
        hybrid_fit hybrid_study meta_methods portfolio_trajectory rate_portfolio reversal
        simulation_collect simulation_engine simulation_forecast simulation_gain
        simulation_metrics trajectory_collect transfer_engine transition_fit transition_state""",
}
MODEL = Path("reports/regret-2026-12-29/predictor.json")
MODEL_SHA = "97c22b0a079af54870f85db1730e04ee19a4cb4c6acba40cc8be6f7075dce09d"


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def inputs():
    from scripts import agent_snapshot as scan, overnight_text as books

    def checked(path, expected=None):
        if path.resolve() != Path.cwd()/path or not path.is_file():
            raise ValueError(f"Missing or linked input {path}")
        raw = path.read_bytes()
        if expected and digest(raw) != expected:
            raise ValueError(f"Digest mismatch {path}")
        # Only these known lines of source code trigger false positives.
        view = raw
        if path == Path("scripts/agent_snapshot.py"):
            if digest(raw) != "a06116caedcad2987f815487d0b3d3d5402b59e4b76570429cb3861c28577f00":
                raise ValueError("Check scanner patterns before staging the changed source")
            return raw
        if path == Path("scripts/overnight_fit.py"):
            view = view.replace(b"self.token = nn.Embedding(256, w)", b"")
        if path == Path("scripts/simulation_local.py"):
            view = view.replace(b"token = fixed[:,input_ids.shape[1]-width]", b"")
        scan._scan_bytes(io.BytesIO(view), path)
        return raw

    for package, modules in MODULES.items():
        for name in modules.split():
            p = Path(package)/(name+".py")
            yield p, checked(p)
    queue = Path("scripts/overnight_queue.py")
    if queue.exists():
        yield queue, checked(queue)
    protocol = Path("docs/overnight-search.md")
    yield protocol, checked(protocol)
    catalog = books.CATALOG.relative_to(Path.cwd())
    yield catalog, checked(catalog, books.CATALOG_SHA256)
    yield MODEL, checked(MODEL, MODEL_SHA)
    for name, metadata in books.SOURCES.items():
        p = books.DEFAULT_ROOT/name/"source.txt"
        yield p, checked(p, metadata["sha256"])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path", type=Path)
    out = cli.parse_args().path
    # The system Python on macOS lacks the dependencies of the secret scanner.
    if sys.prefix != str(Path(".venv").resolve()) and Path(".venv/bin/python").is_file():
        return subprocess.call([".venv/bin/python", "-B", "-m", "scripts.overnight_stage", str(out)])
    if out.suffix != ".zip":
        cli.error("Expected a new .zip path")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        for path, raw in inputs():
            z.writestr(zipfile.ZipInfo(path.as_posix()), raw, compress_type=zipfile.ZIP_DEFLATED)
        frozen = Path("runs/overnight-2026-12-30/freeze.json")
        if frozen.exists():
            from scripts import overnight_queue as q
            q.verify()
            if not set(q.SOURCES) <= set(z.namelist()):
                raise ValueError("Missing frozen input")
            z.writestr(zipfile.ZipInfo(frozen.as_posix()), frozen.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    blob = buffer.getvalue()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as handle:
        handle.write(blob)
    print(out, len(z.filelist), len(blob), digest(blob))


if __name__ == "__main__":
    sys.exit(main())

"""Validate the real fixed-prefix collection before fitting or scoring."""
from collections import defaultdict
import argparse
import json
from pathlib import Path

from . import trajectory_collect as collector
from .trajectory_metrics import _plan


def require(ok, what):
    if not ok:
        raise ValueError(what)


def verify_record(folder, binding, plan_hash, profile):
    rid = binding["run_id"]
    receipt = json.loads((folder / f"{rid}.attempt.json").read_text())
    row = json.loads((folder / f"{rid}.json").read_text())
    for record in (receipt, row):
        require(record["plan_sha256"] == plan_hash and all(record[k] == v for k, v in binding.items()),
                f"Incorrect plan binding for {rid}")
    require(receipt["status"] == "started" and row["status"] == "completed", f"Incomplete {rid}")
    require(row["config"] == collector.config_for(binding, "cuda"), f"Configuration changed for {rid}")
    for name, digest in collector.TEXT_SHA256.items():
        require(row["data"][name]["sha256"] == digest, f"Unexpected {name} split")
    for name in ("trajectory_collect.py", "branching.py"):
        require(row["source_sha256"][name] == collector.file_sha(Path(__file__).with_name(name)),
                f"Source mismatch for {name}, use the archived collection revision")
    before, after = collector.observation_steps(row["steps"])
    require(row["cutoff_step"] == before[-1] and row["prefix_steps"] == before and row["future_steps"] == after
            and len(row["prefix"]) == len(before) and len(row["future"]) == len(after), f"Wrong grid for {rid}")
    checks = row["verification"]
    require(checks["requested"] == profile and checks["cutoff_feature_logging_state_unchanged"],
            f"Wrong instrumentation for {rid}")
    if profile:
        require(checks["saved_checkpoint_suffix_exact"] and checks["saved_checkpoint_final_state_exact"]
                and checks["logging_vs_uninstrumented_final_core_exact"] and checks["absolute_tolerance"] == 0,
                f"Replay failure for {rid}")
    for stage in ("cutoff", "final"):
        entry = row["checkpoints"][stage]
        name = f"{rid}.{stage}.pt"
        require(entry["file"] == name and collector.file_sha(folder / name) == entry["sha256"],
                f"Wrong checkpoint for {rid} at {stage}")
    return row


def match_histories(rows):
    pairs = defaultdict(dict)
    for r in rows:
        key = r["recipe"], r["steps"], r["seed"]
        require(r["schedule"] not in pairs[key], f"Duplicate schedule at {key}")
        pairs[key][r["schedule"]] = r
    for key, pair in pairs.items():
        require(set(pair) == {"flat", "cosine"}, f"Missing twin at {key}")
        for field in ("prefix", "state"):
            require(pair["flat"][field] == pair["cosine"][field], f"{field} changed before divergence at {key}")
    return len(pairs)


def validate(root, prepare=False):
    plan = _plan(root / "plan.json")
    profiles = collector.validate_plan(json.loads((root / "profile.json").read_text()))
    require({r["recipe"] for r in profiles}.isdisjoint(r["recipe"] for r in plan), "Profile in panel")
    summary = {}
    for subset, filename, bindings in (("profile", "profile.json", profiles), ("panel", "plan.json", plan)):
        folder = root / subset
        digest = collector.file_sha(root / filename)
        files = {f"{r['run_id']}.{suffix}" for r in bindings
                 for suffix in ("json", "attempt.json", "cutoff.pt", "final.pt")}
        require({p.name for p in folder.iterdir()} == files, f"Missing or unexpected {subset} files")
        rows = [verify_record(folder, r, digest, subset == "profile") for r in bindings]
        pairs = match_histories(rows)
        summary[subset] = dict(completed=len(rows), failed=0, exact_history_matches=pairs,
                               verified_checkpoints=len(rows)*2, state_columns=len(rows[0]["state"]),
                               plan_sha256=digest, optimizer_steps=sum(r["optimizer_steps_executed"] for r in rows),
                               summed_worker_seconds=sum(r["elapsed_s"] for r in rows),
                               state_logging_seconds=sum(r["state_logging_s"] for r in rows),
                               verification_seconds=sum(r["verification_s"] for r in rows))
    destination = root / "inputs"
    if prepare:
        destination.mkdir()
    for row in rows:
        compact = {key: row[key] for key in collector.PLAN_FIELDS | {"prefix", "state", "future"}}
        path = destination / (row["run_id"] + ".json")
        if prepare:
            collector.write_json(path, compact)
        require(json.loads(path.read_text()) == compact, f"Projection mismatch for {path.name}")
    if prepare:
        collector.write_json(root / "collection-audit.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--prepare", action="store_true", help="Create fresh normalized inputs for all model arms")
    args = parser.parse_args()
    print(json.dumps(validate(args.root, args.prepare), indent=2))

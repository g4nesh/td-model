"""Summarize two audited Marin replays without refitting or dropping predictions."""
import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from audit_marin_poc import accuracy, cluster_mean, require, sha


def comparison(baseline, candidate, groups):
    ids = sorted(set(groups))
    delta = np.abs(baseline) - np.abs(candidate)
    cells = np.asarray([delta[np.asarray(groups) == g].mean(axis=0) for g in ids])
    paired = np.stack((cells[:, -1], cells.mean(axis=1)), axis=1)
    rng = np.random.default_rng(20261122)
    means = paired[rng.integers(0, len(ids), size=(10000, len(ids)))].mean(axis=1)
    return {k: {"mae_reduction": float(paired[:, i].mean()),
                "descriptive_cluster_interval": np.quantile(means[:, i], [.025, .975]).tolist(),
                "groups_improved": int((paired[:, i] > 0).sum())}
            for i, k in enumerate(["endpoint", "five_queries"])}


def summarize(run, diagnostics):
    audit = json.loads(diagnostics.read_text())
    source, summary = run / "manifest.json", run / "summary.json"
    artifacts = run / "artifact-manifest.json"
    require(audit["status"] == "passed", "Need passing replay audit")
    for key, path in (("manifest_sha256", source), ("summary_sha256", summary),
                      ("artifact_manifest_sha256", artifacts)):
        require(audit["inputs"][key] == sha(path), f"Stale diagnostic for {path}")
    for row in json.loads(artifacts.read_text())["files"]:
        require(sha(run/row["path"]) == row["sha256"], "Changed input after diagnostics")
    data = json.loads(summary.read_text())
    panel, = data["panels"]
    require(len(data["attempts"]) == 12 and all(a["status"] == "completed" for a in data["attempts"]),
            "Incomplete pilot")
    directory = run / "ncpl-marin/prefix-0.05"
    rows = [json.loads(x) for x in (directory / "truth.jsonl").read_text().splitlines()]
    sizes = Counter(row["partition"] for row in rows)
    max_train = max(r["query_steps"][-1] for r in rows if r["partition"] == "train")
    truth = {r["run_id"]: r for r in rows if r["partition"] == "test"}
    keys = sorted(truth)
    metrics, errors, groups = {}, {}, []
    for name, model in panel["models"].items():
        path = directory / f"{name}-ensemble-test-predictions.jsonl"
        preds = {r["run_id"]: r for r in map(json.loads, path.read_text().splitlines())}
        require(sorted(preds) == keys, "Prediction support differs")
        cases = [SimpleNamespace(run_id=k, group_id=preds[k]["lineage_cluster_id"],
                                 query_steps=truth[k]["query_steps"], truth=truth[k]["truth"],
                                 horizon=preds[k]["query_horizon"]) for k in keys]
        require(all(c.query_steps == preds[c.run_id]["query_steps"] and len(c.truth) == 5
                    and c.horizon == c.query_steps[-1] for c in cases), "Unexpected query grid")
        lineage = [c.group_id for c in cases]
        require(not groups or lineage == groups, "Inconsistent group assignment")
        groups = lineage
        m = accuracy(cases, {k: preds[k]["predictions"] for k in keys})
        for field in ("terminal_mae", "suffix_mae", "terminal_rmse"):
            require(abs(m[field] - model["scores"]["test"][field]) < 1e-12, "Score mismatch")
        d = np.asarray([preds[k]["predictions"] for k in keys]) - np.asarray([c.truth for c in cases])
        errors[name] = d
        m["per_query_mae"] = [cluster_mean(abs(v), groups) for v in d.T]
        m["endpoint_overestimates"] = int(np.sum(d[:, -1] > 0))
        m["median_absolute_relative_perplexity_error"] = float(np.median(np.abs(np.expm1(d[:, -1]))))
        m["endpoint_p95_unweighted"] = float(np.quantile(abs(d[:, -1]), .95))
        m["dev_endpoint_mae"] = model["scores"]["development"]["terminal_mae"]
        m["by_training_horizon_support"] = {}
        for label, beyond in (("within", False), ("beyond", True)):
            ix = [i for i, c in enumerate(cases) if (c.horizon > max_train) == beyond]
            if ix:
                m["by_training_horizon_support"][label] = accuracy(
                    [cases[i] for i in ix], {keys[i]: preds[keys[i]]["predictions"] for i in ix})
        metrics[name] = m
    return dict(selected_by_development=panel["selected_by_development"], scores=metrics,
                runs=sizes, groups=len(set(groups)), max_training_step=max_train,
                paired_vs_progress_prefix={k: comparison(d, errors["progress_prefix"], groups)
                                           for k, d in errors.items() if k != "progress_prefix"},
                runtime_seconds=data["wall_seconds"], fit_receipt_cpu_seconds=sum(
                    x["process_cpu_seconds"] for x in data["attempts"]),
                diagnostics_seconds=audit["wall_seconds"], verification=audit["verification"],
                git_head=json.loads(source.read_text())["git_head"], manifest_sha256=sha(source),
                diagnostics_sha256=sha(diagnostics))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--grouped", type=Path, required=True)
    p.add_argument("--size", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = {"description": "Exposed retrospective pilots. Paired MAE gains resample whole groups, "
              "10000 draws, seed 20261122, conditional on fitted ensembles. Positive favors progress_prefix.",
              "code_sha256": sha(Path(__file__))}
    for label, run in (("grouped", args.grouped), ("size", args.size)):
        stem, suffix = run.name.rsplit("-", 1)
        result[label] = summarize(run, run.with_name(f"{stem}-diagnostics-{suffix}") / "diagnostics.json")
    with args.output.open("x") as out:
        json.dump(result, out, indent=2, sort_keys=True, allow_nan=False)
        out.write("\n")

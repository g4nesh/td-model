#!/usr/bin/env python3
"""Audit saved experiment predictions and summarize results without fitting models.

Run from any directory with Python 3.11+. Add --plot for the optional Matplotlib
research figure. This is a retrospective analysis of exposed results, not a new
evaluation or a change to the frozen experiment.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics as stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "analysis-2026-11-22"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load(path):
    return json.loads((ROOT / path).read_text())


def lines(path):
    return [json.loads(line) for line in path.open() if line.strip()]


def local_run_path(original):
    # Preserve historical absolute paths in the originals; map only for reading.
    suffix = original.split("/runs/", 1)[1]
    path = (ROOT / "runs" / suffix).resolve()
    if not path.is_relative_to(ROOT / "runs"):
        raise ValueError("Prediction path escaped runs/")
    return path


def public_results(relative, sources):
    report = load(relative)
    results = []
    for task_id, task in report["tasks"].items():
        if task["status"] != "evaluated":
            raise ValueError(f"Unreviewed non-evaluated task: {task_id}")
        expected = min(task["candidates"], key=lambda n: (task["candidates"][n]["validation_mae"], n))
        assert expected == task["selected_by_validation_mae"]
        candidates = {}
        selected_predictions = None
        for name, candidate in task["candidates"].items():
            path = local_run_path(candidate["predictions_path"])
            predictions = lines(path)
            errors = [abs(p["observed_target"] - p["prediction"]) for p in predictions]
            assert len(predictions) == candidate["test"]["rows"]
            assert math.isclose(stats.mean(errors), candidate["test"]["mae"], rel_tol=1e-11, abs_tol=1e-12)
            model = local_run_path(candidate["model_path"])
            assert digest(model) == candidate["model_sha256"]
            sources[str(path.relative_to(ROOT))] = digest(path)
            candidates[name] = {
                "validation_mae": candidate["validation_mae"],
                "test_mae": stats.mean(errors),
                "test_group_balanced_mae": candidate["test"]["group_balanced_mae"],
                "test_pairwise_accuracy": candidate["test"]["ranking"]["pairwise_accuracy_ties_half"],
                "test_selection_regret": candidate["test"]["ranking"]["mean_empirical_selection_regret"],
                "test_interval_group_coverage": candidate["test"].get("interval_group_coverage"),
                "fit_wall_seconds": candidate["fit_wall_seconds"],
            }
            if name == expected:
                selected_predictions = predictions
        d = task["description"]
        selected = candidates[expected]
        dummy = candidates["config__dummy"]
        vals = [p["observed_target"] for p in selected_predictions]
        errors = [abs(p["observed_target"] - p["prediction"]) for p in selected_predictions]
        results.append({
            "task_id": task_id, "source": d["source"]["name"],
            "dataset": d["dataset"]["name"], "metric": d["metric"],
            "counts": task["counts"], "groups": task["groups"],
            "selected_on_validation": expected, "candidates": candidates,
            "test_mae_reduction_vs_dummy": 1 - selected["test_mae"] / dummy["test_mae"] if dummy["test_mae"] else None,
            "test_target_median": stats.median(vals), "test_target_max": max(vals),
            "largest_error_share": max(errors) / sum(errors) if sum(errors) else None,
            "test_completion_status_counts": dict(Counter(p["completion_status"] for p in selected_predictions)),
        })
    return {"experiment": report["experiment"], "excluded": report["excluded"], "tasks": results}


def gpu_results(sources):
    base = "runs/gpu-poc-20261120/"
    rows = lines(ROOT / base / "records.jsonl")
    frozen = load(base + "evaluation/frozen_predictions.json")
    report = load(base + "evaluation/report.json")
    split = load(base + "split.json")
    assert digest(ROOT / base / "records.jsonl") == frozen["corpus_sha256"]
    assert digest(ROOT / base / "split.json") == frozen["split_sha256"]
    assert digest(ROOT / base / "evaluation/frozen_predictions.json") == report["frozen_predictions_sha256"]
    for name, sha in frozen["protocol"]["implementation_sha256"].items():
        assert digest(ROOT / "tdmodel" / name) == sha
    for model in frozen["models"].values():
        assert digest(local_run_path(model["path"])) == model["sha256"]
    groups = defaultdict(dict)
    by_id = {r["run_id"]: r for r in rows}
    assert len(by_id) == len(rows) == 288
    for r in rows:
        m = r["metadata"]
        key = (m["poc_scale"], m["poc_recipe_index"], m["seed"], m["checkpoint_step"])
        action = r["recipe"]["lr_multiplier"]
        assert action not in groups[key]
        assert r["outcome"]["status"] == "completed"
        assert r["recipe"]["wd_multiplier"] == 1
        groups[key][action] = r
    decisions = []
    for key, rs in sorted(groups.items()):
        assert set(rs) == {0.5, 1.0, 2.0}
        control = rs[1.0]["outcome"]["value"]
        for r in rs.values():
            assert r["metadata"]["observed_prefix"] == rs[1.0]["metadata"]["observed_prefix"]
            assert r["metadata"]["observed_telemetry"] == rs[1.0]["metadata"]["observed_telemetry"]
            assert math.isclose(control, r["metadata"]["no_change_final_loss"], abs_tol=1e-12)
            assert math.isclose(control-r["outcome"]["value"], r["metadata"]["benefit"], abs_tol=1e-12)
        losses = {str(a): r["outcome"]["value"] for a, r in rs.items()}
        benefits = {str(a): control-r["outcome"]["value"] for a, r in rs.items()}
        winner = min(rs, key=lambda a: (rs[a]["outcome"]["value"], a != 1, a))
        selections = {}
        part = split["assignments"][rs[1.0]["run_id"]]
        for model, predictions in frozen["test_predictions"].items():
            if part == "test":
                selections[model] = min(rs, key=lambda a: (-predictions[rs[a]["run_id"]], a != 1, a))
        decisions.append({"scale": key[0], "recipe_index": key[1], "seed": key[2],
                          "checkpoint_step": key[3], "partition": part,
                          "base_lr": rs[1.0]["recipe"]["learning_rate"],
                          "base_wd": rs[1.0]["recipe"]["weight_decay"],
                          "losses": losses, "benefits": benefits, "winner": winner,
                          "test_model_selections": selections,
                          "constant_2x_regret": losses["2.0"]-losses[str(winner)]})
    # Independently reconcile frozen predictions with every candidate's segment MAE.
    for segment, metrics in report["segments"].items():
        ids = [i for i, ident in frozen["test_query_identities"].items() if ident["segment"] == segment]
        for model, predictions in frozen["test_predictions"].items():
            errors = [abs(predictions[i] - by_id[i]["metadata"]["benefit"]) for i in ids]
            assert math.isclose(stats.mean(errors), metrics[model]["mae_successful_branches"], abs_tol=1e-12)
    verifications = list((ROOT / base / "parents").glob("*/verification.json"))
    assert len(verifications) == 48
    for path in verifications:
        v = json.loads(path.read_text())
        assert all(v[k] for k in ("checkpoint_unmodified", "sibling_order_independent", "unchanged_resume_equal"))
        sources[str(path.relative_to(ROOT))] = digest(path)
    telemetry = sorted({k for r in rows for p in r["metadata"]["observed_telemetry"] for k in p})
    return {"decisions": decisions, "rows": len(rows),
            "winner_counts": dict(Counter(str(d["winner"]) for d in decisions)),
            "partitions": dict(Counter(d["partition"] for d in decisions)),
            "parameters": sorted({r["model"]["parameter_count"] for r in rows}),
            "telemetry_fields_actually_present": telemetry,
            "missing_planned_telemetry": [k for k in ["update_norm", "update_to_weight_ratio", "optimizer_moment_norm"] if k not in telemetry],
            "cuda_fixture_verification_receipts": len(verifications),
            "validation_metrics": frozen["validation_metrics"], "segments": report["segments"]}


def make_plot(summary, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "svg.hashsalt": "tdmodel-review-20261122"})
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.3), gridspec_kw={"width_ratios": [1.35, 1]})
    decisions = sorted(summary["gpu"]["decisions"], key=lambda d: d["benefits"]["2.0"])
    ax = axes[0]
    for action, color, marker in [("0.5", "#c97930", "x"), ("2.0", "#326b9d", "o")]:
        ax.scatter(range(1, 97), [d["benefits"][action] for d in decisions], s=20,
                   color=color, marker=marker, label=f"{action}× learning rate")
    ax.axhline(0, color="#333333", lw=1, label="Unchanged")
    ax.set(xlabel="Decision points, sorted by measured 2× benefit", ylabel="Final loss improvement vs unchanged (nats/byte)",
           title="GPU study: 2× wins at all 96 decision points")
    ax.legend(loc="upper left", frameon=False, fontsize=10)
    ax.grid(axis="y", alpha=.18)
    ax = axes[1]
    tasks = summary["ncpl"]["tasks"]
    labels, values = [], []
    for t in tasks:
        model = "hist" if t["source"] == "ncpl-marin" else "mlp"
        config = t["candidates"][f"config__{model}"]["test_mae"]
        combined = t["candidates"][f"combined__{model}"]["test_mae"]
        labels.append("Marin\nSame boosted-tree model" if model == "hist" else "StepLaw\nSame MLP ensemble")
        values.append((config, combined))
    for i, (config, combined) in enumerate(values):
        ax.bar(i-.18, 1, width=.32, color="#b8bcc1", label="Configuration only" if i == 0 else None)
        ax.bar(i+.18, combined/config, width=.32, color="#326b9d", label="Configuration + history" if i == 0 else None)
        ax.text(i+.18, combined/config+.035, f"{100*(1-combined/config):.1f}% lower", ha="center", fontsize=10)
    ax.set(xticks=range(len(labels)), xticklabels=labels, ylim=(0, 1.28),
           ylabel="Test MAE relative to configuration only",
           title="Public logs: history improves forecasting")
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    ax.grid(axis="y", alpha=.18)
    fig.subplots_adjust(left=.075, right=.985, bottom=.23, top=.88, wspace=.32)
    fig.text(.075, .055, "Retrospective description. Left: 48 parents, 12 recipe settings, two scales; train/validation/test combined.\n"
             "Right: two distinct loss targets and task-specific models; these are not controlled-intervention results.", fontsize=9, color="#555555")
    fig.savefig(output / "overview.png", dpi=170)
    fig.savefig(output / "overview.svg", metadata={"Date": None})
    svg = output / "overview.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    sources = {}
    files = ["runs/public-config-baselines/report.json", "runs/ncpl-baselines/report.json",
             "runs/baseline-intervention-validation/experiment/report.json",
             "runs/gpu-poc-20261120/records.jsonl", "runs/gpu-poc-20261120/split.json",
             "runs/gpu-poc-20261120/evaluation/report.json", "runs/gpu-poc-20261120/evaluation/frozen_predictions.json",
             "catalog/collected_snapshot.json", "catalog/gpu_poc_execution_20261120.json",
             "reports/gpu-2026-11-20/profiling/signal-summary.json",
             "tdmodel/baselines.py", "tdmodel/branching.py", "tdmodel/poc_evaluation.py", "tdmodel/gpu_poc.py"]
    for path in files:
        sources[path] = digest(ROOT / path)
    summary = {"analysis_date": "2026-11-22", "measurement_date": "2026-11-20",
               "scope": "Retrospective descriptive audit; no retraining, new held-out evaluation, or significance claim.",
               "public": public_results(files[0], sources), "ncpl": public_results(files[1], sources),
               "synthetic": public_results(files[2], sources), "gpu": gpu_results(sources)}
    source_groups = defaultdict(list)
    for task in summary["public"]["tasks"]:
        source_groups[task["source"]].append(task)
    summary["public_by_source"] = {}
    for source, tasks in source_groups.items():
        ratios = [t["test_mae_reduction_vs_dummy"] for t in tasks]
        summary["public_by_source"][source] = {
            "tasks": len(tasks), "wins_vs_dummy": sum(r > 0 for r in ratios),
            "ties_vs_dummy": sum(r == 0 for r in ratios), "losses_vs_dummy": sum(r < 0 for r in ratios),
            "median_relative_mae_reduction": stats.median(ratios),
            "note": "Descriptive per-task ratios, not pooled loss or independent replications; metrics from a dataset can share source runs."}
    summary["sources_sha256"] = sources
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "analysis.json").write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n")
    if args.plot:
        make_plot(summary, OUT)
    print(json.dumps({"public_tasks": len(summary["public"]["tasks"]),
                      "saved_prediction_files_checked": sum("predictions.jsonl" in p for p in sources),
                      "gpu_decisions": len(summary["gpu"]["decisions"]),
                      "gpu_winners": summary["gpu"]["winner_counts"],
                      "sources_hashed": len(sources), "output": str(OUT)}, indent=2))


if __name__ == "__main__":
    main()

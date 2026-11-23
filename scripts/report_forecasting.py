#!/usr/bin/env python3
"""Build inspectable tables/plots from completed F1 runs, without fitting."""
from __future__ import annotations
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tdmodel.forecasting import paired_interval
from tdmodel.schema import write_json


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(run, supplement, output):
    output.mkdir(parents=True, exist_ok=False)
    summaries = [json.loads((folder / "summary.json").read_text()) for folder in (run, supplement)]
    manifests = [json.loads((folder / "manifest.json").read_text()) for folder in (run, supplement)]
    if any(s["status"] != "completed_with_attempt_accounting" for s in summaries):
        raise ValueError("Reports require closed experiment ledgers")
    for key in ("records_sha256", "cohorts"):
        if manifests[0][key] != manifests[1][key]:
            raise ValueError(f"Supplement changed the common cohort contract: {key}")
    for key in ("prefix_fractions", "query_fractions", "model_seeds", "common_eligibility_prefix"):
        if manifests[0]["configuration"][key] != manifests[1]["configuration"][key]:
            raise ValueError(f"Supplement changed {key}")
    combined = deepcopy(summaries[0]["panels"])
    lookup = {(p["cohort"], p["prefix"]): p for p in combined}
    for panel in summaries[1]["panels"]:
        dest = lookup[(panel["cohort"], panel["prefix"])]
        if set(dest["models"]) & set(panel["models"]):
            raise ValueError("Supplement cannot overwrite an existing result")
        dest["models"].update(panel["models"])
    for panel in combined:
        models = panel["models"]
        eligible = {k: v for k, v in models.items() if v["status"] == "completed"}
        key = lambda k: (eligible[k]["scores"]["development"]["terminal_mae"],
                         eligible[k]["inference_and_receipt_wall_seconds"], k)
        panel["selected_by_development"] = min(eligible, key=key)
        panel["configuration_reference"] = min((k for k in eligible if k in ("extratrees_config", "mlp_config", "train_mean")), key=key)
        selected, reference = panel["selected_by_development"], panel["configuration_reference"]
        panel["selected_vs_best_configuration"] = paired_interval(models[reference]["scores"]["test"], models[selected]["scores"]["test"])
        panel["matched_information_comparisons"] = {}
        for config_model, prefix_model in (("extratrees_config", "extratrees_prefix"), ("mlp_config", "mlp_prefix"), ("extratrees_prefix", "residual_extratrees")):
            if config_model in eligible and prefix_model in eligible:
                panel["matched_information_comparisons"][prefix_model + "_vs_" + config_model] = paired_interval(
                    models[config_model]["scores"]["test"], models[prefix_model]["scores"]["test"])
    # Compact public-to-the-private-repo report; complete per-group metrics stay archived.
    compact = deepcopy(combined)
    for panel in compact:
        for entry in panel["models"].values():
            for score in entry.get("scores", {}).values():
                score.pop("group_terminal_mae", None)
                score.pop("actual_fraction_bins_mae", None)
    result = {"stage": "F1_retrospective_development", "sources": [
        {"path": str(folder), "summary_sha256": sha(folder / "summary.json"), "manifest_sha256": sha(folder / "manifest.json"),
         "wall_seconds": s["wall_seconds"], "attempts": len(s["attempts"]),
         "attempt_statuses": sorted({a["status"] for a in s["attempts"]}),
         "fit_wall_seconds": sum(a.get("fit_wall_seconds", 0) for a in s["attempts"]),
         "fit_and_receipt_process_cpu_seconds": sum(a.get("process_cpu_seconds", 0) for a in s["attempts"])}
        for folder, s in zip((run, supplement), summaries)],
        "data_sha256": manifests[0]["records_sha256"],
        "cohort_counts": {key: {k: value[k] for k in ("source_rows", "eligible_rows", "group_counts", "prefix_point_availability", "metric")}
                          for key, value in manifests[0]["cohorts"].items()},
        "panels": compact, "report_script_sha256": sha(__file__),
        "development_revision": "Configuration-only MLP control was added after inspecting the original screen. All outcomes are exposed development evidence."}
    write_json(output / "results.json", result)
    lines = ["# Fixed-prefix forecasting baseline results", "", "Measured November 22, 2026. Exposed retrospective development evidence; the three proposed mechanisms have not been compared head to head.", "", "## Primary 5% screen", "", "Endpoint MAE in source-native nats/token, equal weight per conservative lineage group. Marin is C4 validation loss; StepLaw is smoothed training loss. Do not average the two columns.", "", "| Model | Marin development | Marin held-out | StepLaw development | StepLaw held-out |", "| --- | ---: | ---: | ---: | ---: |"]
    panels5 = {p["cohort"]: p for p in combined if p["prefix"] == .05}
    for name in sorted(panels5["ncpl-marin"]["models"]):
        values = []
        for source in ("ncpl-marin", "ncpl-steplaw"):
            entry = panels5[source]["models"][name]
            values.extend([f"{entry['scores'][part]['terminal_mae']:.6f}" for part in ("development", "test")])
        lines.append("| " + " | ".join([name, *values]) + " |")
    lines += ["", "Selection uses development endpoint MAE; held-out scores do not choose the method. Three fixed seeds are averaged for trees and MLPs; seeds do not add evaluation families.", "", "## Prefix panels", "", "| Source | Prefix | Development-selected model | Held-out endpoint MAE | Held-out suffix MAE | Held-out runs / groups |", "| --- | ---: | --- | ---: | ---: | ---: |"]
    for panel in combined:
        name = panel["selected_by_development"]
        score = panel["models"][name]["scores"]["test"]
        lines.append(f"| {panel['cohort']} | {panel['prefix']:.0%} | {name} | {score['terminal_mae']:.6f} | {score['suffix_mae']:.6f} | {score['runs']} / {score['groups']} |")
    lines += ["", "Every panel uses the same records with at least two observations by 5%: Marin 1,066/2,507, StepLaw 1,169/2,581. This includes initialization where logged. Configuration-only and later-prefix panels therefore describe this logging-dense subset. Suffix training/query support changes with cutoff; cross-prefix trends are pipeline comparisons. Within-panel matched tree/MLP ablations isolate added prefix inputs more directly.", "", "![Fixed-prefix baseline comparison](overview.png)", "", "## Integrity and scope", "", "- One immutable visible prefix serves every future query. Later query times cannot reveal additional history. Held-out inference receives an empty future-truth field.", "- Query timestamps use the first logged point at or after each requested fraction. No future-value interpolation. The last curve value is the endpoint, which may differ from the source's reported final value.", "- Connected split groups join source groups, matching configurations and exact first-five-point signatures. Marin has 87 cross-group signatures; 90 additional joins reduce 1,372 groups to 1,282 before eligibility. This is conservative dependence handling, not certified independent family sampling.", "- Splits are 60% training, 20% development, and the remaining groups held out. The original screen used 144 fits; the missing configuration-only MLP control adds 30 fits. No external pretrained forecasting model, prospective confirmation, calibrated intervals or compute-savings test was run.", "- All fitted transforms use training groups. Invalid outputs or a missing seed invalidate the corresponding model panel; they cannot disappear from a complete-case score.", "- These scored forecasting experiments ran on the Mac CPU. The initially rejected SSH connection was subsequently repaired with explicit approval. GPU environment and restoration checks are separate readiness work, documented in validation.json; they are not forecasting measurements.", "", "Full predictions, fitted models, group assignments, per-seed attempts and hashes are preserved in the artifact snapshot. Compact metrics are in `results.json`; the interpretation and next experiments are in `interpretation.md`.", ""]
    (output / "README.md").write_text("\n".join(lines))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    styles = [("extratrees_config", "Configuration tree", "#8a8a8a"), ("mlp_config", "Configuration MLP", "#b9904d"),
              ("extratrees_prefix", "Prefix tree", "#277da8"), ("mlp_prefix", "Prefix MLP", "#5b54a4")]
    for ax, source, title in zip(axes, ("ncpl-marin", "ncpl-steplaw"), ("Marin · validation loss", "StepLaw · smoothed training loss")):
        panels = [p for p in combined if p["cohort"] == source]
        for name, label, color in styles:
            rows = [p for p in panels if name in p["models"]]
            ax.plot([p["prefix"] * 100 for p in rows], [p["models"][name]["scores"]["test"]["terminal_mae"] for p in rows], marker="o", markersize=4, label=label, color=color)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel("Allowed observed prefix (%)")
        ax.set_ylabel("Held-out endpoint MAE (nats/token)")
        ax.grid(axis="y", alpha=.2)
        ax.set_xticks([0, 5, 10, 25, 50])
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle("Fixed-prefix forecasts on a common 5%-eligible cohort", fontweight="bold")
    fig.tight_layout()
    fig.savefig(output / "overview.png", dpi=180)
    fig.savefig(output / "overview.svg")
    svg = output / "overview.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    plt.close(fig)
    return {"output": str(output), "panels": len(combined)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("supplement", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.run, args.supplement, args.output)))


if __name__ == "__main__":
    main()

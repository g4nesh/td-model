"""Fixed-protocol evaluation of the real small-to-large branching POC.

No GPU work is performed here. Prediction artifacts and model selection are
frozen before test outcomes are consulted for scoring. This is a practical
local data-flow separation, not an external timestamped preregistration.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from .baselines import DropConstantFeatures, _pipeline, feature_row
from .schema import canonical_hash, file_sha256, read_jsonl, task_key, write_json
from .splits import validate_split
from .gpu_poc import RECIPES as RECIPE_GRID, VALIDATION_RECIPES, TEST_RECIPES, base_config, grid


TRAIN_RECIPES = tuple(i for i in range(12) if i not in VALIDATION_RECIPES + TEST_RECIPES)
ACTIONS = ((0.5, 1.0), (1.0, 1.0), (2.0, 1.0))


@lru_cache(maxsize=1)
def _design():
    return {(cfg["metadata"]["poc_scale"], cfg["metadata"]["poc_recipe_index"], cfg["seed"]): cfg
            for _, cfg in grid(base_config(".", device="cpu"))}


def _checkpoint_variant(checkpoint_steps):
    points = tuple(checkpoint_steps)
    if points not in ((300, 600), (500,)):
        raise ValueError("Checkpoint variant must be declared as [300,600] or [500]")
    return points


CANDIDATES = {
    "nearest": ("nearest", "combined"),
    "config_tree": ("hist", "config"),
    "combined_tree": ("hist", "combined"),
}


def protocol(checkpoint_steps=(300, 600)) -> dict:
    checkpoint_steps = _checkpoint_variant(checkpoint_steps)
    return {
        "version": 1,
        "recipe_grid": [{"index": i, "learning_rate": lr, "weight_decay": wd} for i, (lr, wd) in enumerate(RECIPE_GRID)],
        "small": {"width": 128, "layers": 4}, "large": {"width": 256, "layers": 4},
        "heads": 4, "context_length": 256, "batch_size": 8, "terminal_step": 1000,
        "seeds_by_recipe": {str(i): sorted(seed for scale, index, seed in _design() if scale == "small" and index == i) for i in range(12)},
        "checkpoint_steps": list(checkpoint_steps),
        "actions": [list(action) for action in ACTIONS],
        "train_small_recipes": list(TRAIN_RECIPES),
        "validation_small_recipes": list(VALIDATION_RECIPES),
        "test_small_recipes": list(TEST_RECIPES),
        "large_partition": "test_only_all_recipes",
        "model_candidates": CANDIDATES,
        "selection_rule": "validation mean empirical action regret, then harmful fraction, then MAE, then name",
        "constant_action_rule": "training only, complete support and no observed failure/censoring, maximum mean benefit",
        "prediction_intervals": "not reported: only two independent validation recipe groups",
        "primary_target": "matched terminal validation-loss benefit vs unchanged continuation",
        "evidence_scope": "offline action-selection replay; no online compute-savings claim",
        "preprocessing": "numeric/categorical training-only vectorization, constant-column removal, and standardization",
        "implementation_sha256": {
            "poc_evaluation.py": file_sha256(__file__),
            "baselines.py": file_sha256(Path(__file__).with_name("baselines.py")),
            "gpu_poc.py": file_sha256(Path(__file__).with_name("gpu_poc.py")),
        },
    }


def write_protocol(path, *, checkpoint_steps=(300, 600)) -> dict:
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    value = protocol(checkpoint_steps)
    value["protocol_sha256"] = canonical_hash(value)
    write_json(path, value)
    return value


def _identity(record: dict) -> dict:
    metadata, recipe, model = record["metadata"], record["recipe"], record["model"]
    index, scale, seed = metadata.get("poc_recipe_index"), metadata.get("poc_scale"), metadata.get("seed")
    if type(index) is not int or index not in range(12) or scale not in ("small", "large") or type(seed) is not int:
        raise ValueError("POC requires recipe index 0..11, scale small/large, and an integer seed")
    if metadata.get("continuation_seed") is not None:
        raise ValueError("The fixed POC uses original continuation RNG only; keep signal-check repeats separate")
    if (scale, index, seed) not in _design():
        raise ValueError("Seed does not match the frozen recipe-specific GPU design")
    lr, wd = RECIPE_GRID[index]
    if not math.isclose(recipe.get("learning_rate", -1), lr, rel_tol=1e-10) or not math.isclose(recipe.get("weight_decay", -1), wd, rel_tol=1e-10):
        raise ValueError("Recipe index does not match the fixed LR/WD grid")
    if any(model.get(key) != value for key, value in {"width": 128 if scale == "small" else 256, "layers": 4, "heads": 4, "context_length": 256}.items()):
        raise ValueError("Model shape differs from the fixed POC protocol")
    if recipe.get("batch_size") != 8 or record["budget"] != {"axis": "steps", "planned": 1000}:
        raise ValueError("POC requires batch size 8 and 1000-step planned horizon")
    checkpoint = metadata.get("checkpoint_step")
    if checkpoint not in (300, 500, 600) or metadata.get("target_step") != 1000:
        raise ValueError("Unexpected POC checkpoint or terminal horizon")
    action = (recipe.get("lr_multiplier"), recipe.get("wd_multiplier"))
    if action not in ACTIONS:
        raise ValueError("Action is outside the fixed three-LR-action grid with WD multiplier one")
    if record["experiment_type"] != "controlled_intervention" or record["provenance"]["kind"] != "measured":
        raise ValueError("The real POC requires measured controlled-intervention records")
    if record["provenance"].get("filtered_failures") is not False:
        raise ValueError("POC input must retain failures rather than filter them")
    if record["metric"]["direction"] != "min" or not record.get("parent_run_id"):
        raise ValueError("POC requires loss-minimization and identified parent trajectories")
    if scale == "large":
        partition = "test"
        segment = "large_train_recipes" if index in TRAIN_RECIPES else "large_development_recipes" if index in VALIDATION_RECIPES else "large_heldout_recipes"
    else:
        partition = "train" if index in TRAIN_RECIPES else "validation" if index in VALIDATION_RECIPES else "test"
        segment = "small_heldout_recipes" if partition == "test" else "small_" + partition
    return {
        "recipe_index": index, "scale": scale, "seed": seed,
        "checkpoint_step": checkpoint, "action": action,
        "partition": partition, "segment": segment,
        "decision": (scale, index, seed, checkpoint),
        "recipe_group": (scale, index),
    }


def prepare_poc_split(records_path, split_path, *, require_complete: bool = True, checkpoint_steps=(300, 600), collection_decision_path=None) -> dict:
    """Assign recipes, never seeds/windows/actions, using the fixed protocol."""
    split_path = Path(split_path)
    if split_path.exists():
        raise FileExistsError(split_path)
    decision_hash = None
    if collection_decision_path is not None:
        decision = json.loads(Path(collection_decision_path).read_text())
        if decision.get("status") != "fits":
            raise ValueError("Collection decision must authorize a fitting checkpoint variant")
        checkpoint_steps = [round(float(fraction) * 1000) for fraction in decision["checkpoints"]]
        decision_hash = file_sha256(collection_decision_path)
    checkpoint_steps = _checkpoint_variant(checkpoint_steps)
    frozen_protocol = protocol(checkpoint_steps)
    assignments, identities, tasks, recipe_groups, parents = {}, set(), set(), defaultdict(set), {}
    reverse_parents, decision_states = {}, {}
    for record in read_jsonl(records_path):
        identity = _identity(record)
        if identity["checkpoint_step"] not in checkpoint_steps:
            raise ValueError("Branch checkpoint differs from the declared collection variant")
        token = (*identity["decision"], *identity["action"])
        if token in identities or record["run_id"] in assignments:
            raise ValueError("Duplicate POC branch identity")
        identities.add(token)
        assignments[record["run_id"]] = identity["partition"]
        tasks.add(task_key(record))
        recipe_groups[identity["recipe_group"]].add(record["group_id"])
        parent = record["parent_run_id"]
        expected_parent = (identity["scale"], identity["recipe_index"], identity["seed"])
        if parent in parents and parents[parent] != expected_parent:
            raise ValueError("A parent ID aliases multiple independent trajectories")
        parents[parent] = expected_parent
        if expected_parent in reverse_parents and reverse_parents[expected_parent] != parent:
            raise ValueError("A planned trajectory has multiple parent IDs")
        reverse_parents[expected_parent] = parent
        state_hash = canonical_hash({key: record["metadata"].get(key) for key in ("observed_prefix", "observed_telemetry", "checkpoint_step")})
        if identity["decision"] in decision_states and decision_states[identity["decision"]] != state_hash:
            raise ValueError("Sibling actions do not share identical pre-action observations")
        decision_states[identity["decision"]] = state_hash
    expected = {
        (scale, index, seed, checkpoint, *action)
        for scale, index, seed in _design()
        for checkpoint in checkpoint_steps for action in ACTIONS
    }
    if require_complete and identities != expected:
        raise ValueError(f"Incomplete POC matrix: missing {len(expected - identities)} of {len(expected)} branches")
    if len(tasks) != 1:
        raise ValueError("POC must use one common task/metric/dataset identity across scales")
    # Both seeds and every checkpoint/action of a recipe must already share a
    # group; this preserves the intended unit of independence downstream.
    if any(len(groups) != 1 for groups in recipe_groups.values()):
        raise ValueError("Each scale/recipe must have one group across seeds and actions")
    manifest = {
        "schema_version": 1, "corpus_sha256": file_sha256(records_path),
        "strategy": "fixed_poc_recipe_and_scale_holdout", "seed": 17,
        "protocol": frozen_protocol, "protocol_sha256": canonical_hash(frozen_protocol),
        "collection_decision_sha256": decision_hash,
        "require_complete": require_complete, "missing_branches": len(expected - identities),
        "assignments": assignments, "counts": dict(Counter(assignments.values())),
        "recipe_groups": len(recipe_groups), "parent_trajectories": len(parents),
        "preregistration_note": "Fixed code protocol; use write_protocol before collection for a local frozen specification, not an external preregistration claim.",
    }
    validate_split(records_path, manifest)
    write_json(split_path, manifest)
    return manifest


def _observable(record: dict) -> dict:
    """Drop every outcome and all post-action measurements before prediction."""
    observable = {key: record[key] for key in ("run_id", "group_id", "parent_run_id", "source", "experiment_type", "model", "dataset", "recipe", "metric", "budget")}
    observable["metadata"] = {key: record["metadata"].get(key, []) for key in ("observed_prefix", "observed_telemetry")}
    observable["metadata"]["checkpoint_step"] = record["metadata"]["checkpoint_step"]
    observable["curve"] = []
    return observable


def _benefit(record: dict) -> float | None:
    """Read a target only for a verified successful complete continuation."""
    if record["outcome"]["status"] != "completed":
        return None
    value, reference = record["outcome"].get("value"), record["metadata"].get("no_change_final_loss")
    if not isinstance(value, (int, float)) or not isinstance(reference, (int, float)) or not math.isfinite(value) or not math.isfinite(reference):
        return None
    curve = record["curve"]
    if not curve or curve[-1]["step"] != 1000 or not math.isclose(curve[-1]["value"], value, abs_tol=1e-10):
        raise ValueError("Completed POC target disagrees with terminal curve observation")
    benefit = reference - value
    identity = _identity(record)
    if identity["action"] == (1.0, 1.0) and not math.isclose(benefit, 0, abs_tol=1e-8):
        raise ValueError("Unchanged branch has nonzero matched benefit")
    return benefit


def _choose(decision_rows: list[dict], values: dict[str, float]) -> str:
    # Prespecified tie-break prefers unchanged, then smaller multiplier tuple.
    return min(decision_rows, key=lambda row: (-values[row["run_id"]], _identity(row)["action"] != (1.0, 1.0), _identity(row)["action"]))["run_id"]


def _score(rows: list[dict], predictions: dict[str, float] | None, constant_action=None) -> dict:
    decisions = defaultdict(list)
    targets, statuses = {}, Counter()
    for record in rows:
        identity = _identity(record)
        decisions[identity["decision"]].append(record)
        targets[record["run_id"]] = _benefit(record)
        statuses[record["outcome"]["status"]] += 1
    residuals, regrets, harmful, selected_statuses, pair_scores, improvements = [], [], [], Counter(), [], []
    unknown_selection = 0
    missing_action_decisions = 0
    invalid_control_decisions = 0
    for decision_rows in decisions.values():
        references = [r["metadata"].get("no_change_final_loss") for r in decision_rows if targets[r["run_id"]] is not None]
        if references and not all(math.isclose(references[0], x, abs_tol=1e-10) for x in references):
            raise ValueError("Sibling branches disagree on their unchanged control")
        control_rows = [r for r in decision_rows if _identity(r)["action"] == (1.0, 1.0)]
        if not control_rows or targets[control_rows[0]["run_id"]] is None:
            invalid_control_decisions += 1
            continue
        if constant_action is None:
            chosen_id = _choose(decision_rows, predictions)
        else:
            matched = [r["run_id"] for r in decision_rows if _identity(r)["action"] == tuple(constant_action)]
            if not matched:
                missing_action_decisions += 1
                continue
            chosen_id = matched[0]
        chosen = next(r for r in decision_rows if r["run_id"] == chosen_id)
        selected_statuses[chosen["outcome"]["status"]] += 1
        chosen_benefit = targets[chosen_id]
        if chosen_benefit is None:
            unknown_selection += 1
        else:
            available = [targets[r["run_id"]] for r in decision_rows if targets[r["run_id"]] is not None]
            regrets.append(max(available) - chosen_benefit)
            harmful.append(chosen_benefit < 0)
            improvements.append(chosen_benefit)
        if predictions is not None:
            successful = [r for r in decision_rows if targets[r["run_id"]] is not None]
            residuals.extend(abs(predictions[r["run_id"]] - targets[r["run_id"]]) for r in successful)
            for first, second in itertools.combinations(successful, 2):
                actual = targets[first["run_id"]] - targets[second["run_id"]]
                if math.isclose(actual, 0, abs_tol=1e-10):
                    continue
                estimated = predictions[first["run_id"]] - predictions[second["run_id"]]
                pair_scores.append(.5 if math.isclose(estimated, 0, abs_tol=1e-10) else float(actual * estimated > 0))
    selected_count = sum(selected_statuses.values())
    return {
        "rows": len(rows), "decisions": len(decisions),
        "independent_recipe_groups": len({_identity(r)["recipe_group"] for r in rows}),
        "observed_status_counts": dict(statuses), "selected_status_counts": dict(selected_statuses),
        "selected_failure_fraction": selected_statuses["failed"] / selected_count if selected_count else None,
        "selected_censored_fraction": selected_statuses["censored"] / selected_count if selected_count else None,
        "selected_without_known_target": unknown_selection,
        "missing_action_decisions": missing_action_decisions, "invalid_control_decisions": invalid_control_decisions,
        "mean_action_regret_success_conditioned": float(np.mean(regrets)) if regrets else None,
        "harmful_fraction_success_conditioned": float(np.mean(harmful)) if harmful else None,
        "mean_benefit_success_conditioned": float(np.mean(improvements)) if improvements else None,
        "mae_successful_branches": float(np.mean(residuals)) if residuals else None,
        "pairwise_accuracy_successful_siblings": float(np.mean(pair_scores)) if pair_scores else None,
        "pair_count": len(pair_scores),
        "intervals": None,
        "limitations": ["Regret and harm condition on successful measured targets; failed selections remain separate, never assigned invented losses.", "The empirical best action is noisy; decisions within a recipe group are correlated.", "Two validation recipe groups cannot support a calibrated interval claim."],
    }


def _training_constant(rows: list[dict]) -> tuple[tuple[float, float], dict]:
    decisions = {_identity(r)["decision"] for r in rows}
    by_action = defaultdict(list)
    for row in rows:
        by_action[_identity(row)["action"]].append(row)
    eligible, audit = {}, {}
    for action in ACTIONS:
        candidates = by_action[action]
        values = [_benefit(r) for r in candidates]
        complete = len(candidates) == len(decisions) and all(value is not None for value in values)
        mean = float(np.mean(values)) if complete else None
        audit[str(action)] = {"rows": len(candidates), "required_decisions": len(decisions), "eligible": complete, "mean_benefit": mean}
        if complete:
            eligible[action] = mean
    if not eligible:
        raise ValueError("No constant action has complete successful training support; do not impute failed outcomes")
    chosen = min(eligible, key=lambda action: (-eligible[action], action != (1.0, 1.0), action))
    return chosen, audit


def evaluate_poc(records_path, split_path, output_dir, *, seed: int = 17) -> dict:
    """Freeze fitting, validation selection and all predictions before scoring test."""
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(output_dir)
    split = json.loads(Path(split_path).read_text())
    validate_split(records_path, split)
    frozen_protocol = protocol(split.get("protocol", {}).get("checkpoint_steps", []))
    if split.get("protocol_sha256") != canonical_hash(frozen_protocol) or canonical_hash(split.get("protocol")) != canonical_hash(frozen_protocol):
        raise ValueError("Split does not match the frozen POC protocol")
    rows = list(read_jsonl(records_path))
    identities = {r["run_id"]: _identity(r) for r in rows}
    if any(split["assignments"][r["run_id"]] != identities[r["run_id"]]["partition"] for r in rows):
        raise ValueError("Assignments differ from the fixed recipe/scale protocol")
    partitions = {part: [r for r in rows if identities[r["run_id"]]["partition"] == part] for part in ("train", "validation", "test")}
    if any(not group for group in partitions.values()):
        raise ValueError("POC evaluation requires all three partitions")
    train = [(r, _benefit(r)) for r in partitions["train"]]
    fitted = [(r, y) for r, y in train if y is not None]
    if len(fitted) < 2:
        raise ValueError("Insufficient successful training branches")
    constant, constant_audit = _training_constant(partitions["train"])
    output_dir.mkdir(parents=True, exist_ok=True)
    all_predictions, validation_metrics, model_artifacts = {}, {}, {}
    for name, (model_name, feature_set) in CANDIDATES.items():
        pipeline = _pipeline(model_name, seed, len(fitted))
        features = [feature_row(_observable(r), target_step=1000, feature_set=feature_set) for r, _ in fitted]
        with threadpool_limits(limits=1):
            pipeline.fit(features, np.asarray([y for _, y in fitted]))
        query_rows = partitions["validation"] + partitions["test"]
        query_features = [feature_row(_observable(r), target_step=1000, feature_set=feature_set) for r in query_rows]
        with threadpool_limits(limits=1):
            values = pipeline.predict(query_features)
        predictions = {r["run_id"]: float(value) for r, value in zip(query_rows, values, strict=True)}
        if not all(math.isfinite(value) for value in predictions.values()):
            raise ValueError("Nonfinite predictor output")
        validation_metrics[name] = _score(partitions["validation"], predictions)
        all_predictions[name] = predictions
        path = output_dir / f"{name}.joblib"
        joblib.dump({"pipeline": pipeline, "feature_set": feature_set, "protocol_sha256": canonical_hash(frozen_protocol), "target": "matched_loss_benefit", "seed": seed}, path)
        model_artifacts[name] = {"path": str(path.resolve()), "sha256": file_sha256(path)}
    def selection_key(name):
        metrics = validation_metrics[name]
        regret, harm, mae = (metrics[field] for field in ("mean_action_regret_success_conditioned", "harmful_fraction_success_conditioned", "mae_successful_branches"))
        if regret is None or harm is None or mae is None or metrics["selected_without_known_target"]:
            return (math.inf, math.inf, math.inf, name)
        return (regret, harm, mae, name)
    selected = min(CANDIDATES, key=selection_key)
    if not math.isfinite(selection_key(selected)[0]):
        raise ValueError("No candidate has a fully observed validation selection; no arbitrary failure penalties used")
    frozen = {
        "schema_version": 1, "protocol": frozen_protocol, "protocol_sha256": canonical_hash(frozen_protocol),
        "corpus_sha256": file_sha256(records_path), "split_sha256": file_sha256(split_path),
        "seed": seed, "selected_model": selected, "constant_action_selected_on_train": list(constant),
        "constant_selection_audit": constant_audit, "validation_metrics": validation_metrics,
        "models": model_artifacts,
        "test_predictions": {name: {r["run_id"]: all_predictions[name][r["run_id"]] for r in partitions["test"]} for name in CANDIDATES},
        "test_query_identities": {r["run_id"]: identities[r["run_id"]] for r in partitions["test"]},
        "freeze_note": "No test outcomes accessed by target/scoring functions before this artifact is written. Raw JSON parsing and identity validation necessarily read the containing records.",
    }
    write_json(output_dir / "frozen_predictions.json", frozen)
    frozen_hash = file_sha256(output_dir / "frozen_predictions.json")
    # Target access on test starts only below this point.
    segments = defaultdict(list)
    for row in partitions["test"]:
        segments[identities[row["run_id"]]["segment"]].append(row)
    scores = {}
    for segment, segment_rows in sorted(segments.items()):
        scores[segment] = {
            "unchanged": _score(segment_rows, None, constant_action=(1.0, 1.0)),
            "train_selected_constant": _score(segment_rows, None, constant_action=constant),
            **{name: _score(segment_rows, all_predictions[name]) for name in CANDIDATES},
        }
        scores[segment]["validation_selected_model"] = {"name": selected, "metrics": scores[segment][selected]}
    report = {
        "schema_version": 1, "protocol_sha256": canonical_hash(frozen_protocol),
        "frozen_predictions_sha256": frozen_hash, "selected_model": selected,
        "constant_action": list(constant), "segments": scores,
        "training_statuses": dict(Counter(r["outcome"]["status"] for r in partitions["train"])),
        "validation_statuses": dict(Counter(r["outcome"]["status"] for r in partitions["validation"])),
        "matrix_complete": split.get("missing_branches", 0) == 0,
        "claims": ["Fixed recipe-group split, with all larger models held out from fitting and selection.", "Large development recipes were seen in model selection at the small scale, and are reported separately.", "No test-driven model selection, calibrated prediction intervals, or online GPU savings claim."],
    }
    write_json(output_dir / "report.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prereg = commands.add_parser("protocol")
    prereg.add_argument("output")
    prereg.add_argument("--checkpoint-steps", type=int, nargs="+", default=[300, 600])
    split = commands.add_parser("split")
    split.add_argument("records")
    split.add_argument("output")
    split.add_argument("--allow-incomplete", action="store_true")
    split.add_argument("--checkpoint-steps", type=int, nargs="+", default=[300, 600])
    split.add_argument("--collection-decision")
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("records")
    evaluate.add_argument("split")
    evaluate.add_argument("output")
    evaluate.add_argument("--seed", type=int, default=17)
    args = parser.parse_args(argv)
    if args.command == "protocol":
        result = write_protocol(args.output, checkpoint_steps=args.checkpoint_steps)
    elif args.command == "split":
        result = prepare_poc_split(args.records, args.output, require_complete=not args.allow_incomplete, checkpoint_steps=args.checkpoint_steps, collection_decision_path=args.collection_decision)
    else:
        result = evaluate_poc(args.records, args.split, args.output, seed=args.seed)
    print(json.dumps({key: value for key, value in result.items() if key not in ("assignments", "segments", "protocol")}, indent=2))


if __name__ == "__main__":
    main()

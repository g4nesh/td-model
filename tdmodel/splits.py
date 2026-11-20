"""Split whole experiment groups before deriving training examples."""
from __future__ import annotations
from collections import Counter, defaultdict
from pathlib import Path
from .schema import canonical_hash, file_sha256, read_jsonl, task_key, write_json


def _value(record, field):
    value = record
    for key in field.split("."):
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def make_split(records_path, output_path, *, seed=17, test_fraction=.15, validation_fraction=.15, holdout_field=None, holdout_values=None, minimum_test_value=None):
    if Path(output_path).exists():
        raise FileExistsError(output_path)
    if not 0 < test_fraction < 1 or not 0 < validation_fraction < 1 or test_fraction + validation_fraction >= 1:
        raise ValueError("Split fractions must be positive and leave training data")
    allowed = {"source.name", "dataset.name", "model.family", "model.parameter_count", "recipe_family", "experiment_type"}
    if holdout_field and holdout_field not in allowed:
        raise ValueError(f"Holdout field must be one of {sorted(allowed)}")
    if holdout_field and not holdout_values and minimum_test_value is None:
        raise ValueError("Holdout requires values or minimum_test_value")
    if minimum_test_value is not None and holdout_field != "model.parameter_count":
        raise ValueError("Minimum threshold only supports model.parameter_count")
    groups = defaultdict(list)
    group_tasks = defaultdict(set)
    forced_test = set()
    ids = set()
    for r in read_jsonl(records_path):
        rid, gid = r["run_id"], r["group_id"]
        if rid in ids:
            raise ValueError("Duplicate run IDs; assemble corpus first")
        ids.add(rid)
        groups[gid].append(rid)
        group_tasks[gid].add(task_key(r))
        if holdout_field:
            value = _value(r, holdout_field)
            if value in (holdout_values or []) or (minimum_test_value is not None and isinstance(value, (int, float)) and value >= minimum_test_value):
                forced_test.add(gid)
    if holdout_field and not forced_test:
        raise ValueError("Requested holdout matched no groups")
    strata = defaultdict(list)
    for gid in groups:
        if gid not in forced_test:
            strata[tuple(sorted(group_tasks[gid]))].append(gid)
    assignments = {}
    notes = []
    for key, gids in sorted(strata.items()):
        gids.sort(key=lambda g: canonical_hash([seed, g]))
        n = len(gids)
        if holdout_field:
            n_test = 0
            n_val = min(n - 1, max(1, round(n * validation_fraction))) if n >= 2 else 0
        else:
            n_test = max(1, round(n * test_fraction)) if n >= 3 else 0
            n_val = min(n - n_test - 1, max(1, round(n * validation_fraction))) if n >= 3 else 0
        if n_val == 0 or (not holdout_field and n_test == 0):
            notes.append({"tasks": list(key), "groups": n, "reason": "insufficient_groups_for_all_partitions"})
        for i, gid in enumerate(gids):
            part = "test" if i < n_test else "validation" if i < n_test + n_val else "train"
            for rid in groups[gid]:
                assignments[rid] = part
    for gid in forced_test:
        assignments.update({rid: "test" for rid in groups[gid]})
    group_assignment = {gid: assignments[rids[0]] for gid, rids in groups.items()}
    result = {"schema_version": 1, "corpus_sha256": file_sha256(records_path), "seed": seed, "strategy": "group_holdout" if holdout_field else "group_stratified", "test_fraction": test_fraction, "validation_fraction": validation_fraction, "holdout_field": holdout_field, "holdout_values": holdout_values, "minimum_test_value": minimum_test_value, "assignments": assignments, "group_assignments": group_assignment, "counts": dict(Counter(assignments.values())), "group_counts": dict(Counter(group_assignment.values())), "warnings": notes}
    if holdout_field and "train" not in result["counts"]:
        raise ValueError("Holdout consumes every group")
    validate_split(records_path, result)
    write_json(output_path, result)
    return result


def validate_split(records_path, manifest):
    if manifest.get("corpus_sha256") != file_sha256(records_path):
        raise ValueError("Split corpus hash mismatch")
    assigned = manifest.get("assignments", {})
    seen, grouped, parents, recipes, contents = set(), {}, {}, {}, {}
    from .schema import recipe_id
    from .corpus import content_signature
    for r in read_jsonl(records_path):
        rid = r["run_id"]
        if rid in seen:
            raise ValueError("Duplicate run ID")
        seen.add(rid)
        part = assigned.get(rid)
        if part not in {"train", "validation", "test"}:
            raise ValueError(f"Missing/invalid assignment for {rid}")
        checks = [(grouped, r["group_id"]), (recipes, recipe_id(r)), (contents, content_signature(r)),
                  (parents, (r["source"]["name"], rid))]
        if r.get("parent_run_id"):
            checks.append((parents, (r["source"]["name"], r["parent_run_id"])))
        for store, key in checks:
            if key in store and store[key] != part:
                raise ValueError(f"Related experiments cross splits: {key}")
            store[key] = part
    if set(assigned) != seen:
        raise ValueError("Split has extra or missing run IDs")
    return True

"""Audited corpus assembly and experimental grouping without loading all curves."""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import json
import re

from .schema import canonical_hash, file_sha256, read_jsonl, recipe_id, task_key, write_json


class UnionFind:
    def __init__(self):
        self.parents = {}

    def find(self, key):
        self.parents.setdefault(key, key)
        root = key
        while self.parents[root] != root:
            root = self.parents[root]
        while key != root:
            next_key = self.parents[key]
            self.parents[key] = root
            key = next_key
        return root

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parents[max(a, b)] = min(a, b)


def content_signature(record):
    fields = ("experiment_type", "model", "dataset", "recipe", "metric", "budget", "curve", "outcome")
    return canonical_hash({**{k: record[k] for k in fields}, "provenance_kind": record["provenance"]["kind"]})


def _slug(value):
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", value)[:60] + "-" + canonical_hash(value)[:8]


def audit(path):
    counters = {key: Counter() for key in ("sources", "experiment_types", "recipe_families", "provenance_kinds", "statuses", "tasks")}
    ids, groups, trajectories = set(), set(), set()
    points = 0
    short_curves = 0
    task_details = {}
    for r in read_jsonl(path):
        if r["run_id"] in ids:
            raise ValueError(f"Duplicate run_id {r['run_id']}")
        ids.add(r["run_id"])
        groups.add(r["group_id"])
        trajectories.add((r["source"]["name"], r.get("parent_run_id") or r["run_id"]))
        k = task_key(r)
        for name, value in (("sources", r["source"]["name"]), ("experiment_types", r["experiment_type"]), ("recipe_families", r["recipe_family"]), ("provenance_kinds", r["provenance"]["kind"]), ("statuses", r["outcome"]["status"]), ("tasks", k)):
            counters[name][value] += 1
        task_details[k] = {"source": r["source"]["name"], "experiment_type": r["experiment_type"], "model_family": r["model"]["family"], "dataset": r["dataset"], "metric": r["metric"], "budget_axis": r["budget"]["axis"]}
        points += len(r["curve"])
        short_curves += len(r["curve"]) < 2
    return {"schema_version": 1, "corpus_sha256": file_sha256(path), "records": len(ids), "groups": len(groups), "metric_trajectory_identifiers": len(trajectories), "curve_points": points, "curves_shorter_than_two": short_curves, **{k: dict(v) for k, v in counters.items()}, "task_details": task_details, "count_note": "One record is one metric trajectory; groups and records are not guaranteed independent experiments. Use source manifests for raw run counts."}


def assemble(inputs, output_dir):
    inputs = [Path(p).resolve() for p in inputs]
    if not inputs or len(set(inputs)) != len(inputs):
        raise ValueError("Supply distinct source records.jsonl files")
    out = Path(output_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Output must be empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    uf = UnionFind()
    seen_ids, by_signature, retained, aliases = {}, {}, set(), []
    count = 0
    for path in inputs:
        for r in read_jsonl(path):
            count += 1
            rid = r["run_id"]
            sig = content_signature(r)
            # Register every occurrence's edges, including same-ID aliases.
            uf.union(rid, "group:" + r["source"]["name"] + ":" + r["group_id"])
            uf.union(rid, "recipe:" + recipe_id(r))
            uf.union(rid, "parent:" + r["source"]["name"] + ":" + rid)
            if r.get("parent_run_id"):
                uf.union(rid, "parent:" + r["source"]["name"] + ":" + r["parent_run_id"])
            if rid in seen_ids:
                if seen_ids[rid] != sig:
                    raise ValueError(f"Conflicting records with identical ID: {rid}")
                aliases.append({"duplicate": rid, "retained": rid, "reason": "same_id_same_content"})
                continue
            seen_ids[rid] = sig
            if sig in by_signature:
                uf.union(rid, by_signature[sig])
                aliases.append({"duplicate": rid, "retained": by_signature[sig], "reason": "same_normalized_content"})
            else:
                by_signature[sig] = rid
                retained.add(rid)
    # Groups include every alias and sibling before removing duplicates.
    groups = defaultdict(list)
    for rid in seen_ids:
        groups[uf.find(rid)].append(rid)
    group_ids = {root: "component:" + canonical_hash(sorted(members))[:24] for root, members in groups.items()}
    handles = {}
    written = set()
    try:
        with (out / "records.jsonl").open("w", encoding="utf-8") as combined:
            for path in inputs:
                for original in read_jsonl(path):
                    rid = original["run_id"]
                    if rid not in retained or rid in written:
                        continue
                    written.add(rid)
                    r = dict(original)
                    r["group_id"] = group_ids[uf.find(rid)]
                    r["metadata"] = {**r.get("metadata", {}), "original_group_id": original["group_id"]}
                    line = json.dumps(r, sort_keys=True, allow_nan=False) + "\n"
                    combined.write(line)
                    partition = Path("partitions") / _slug(r["experiment_type"]) / (_slug(r["recipe_family"]) + ".jsonl")
                    if partition not in handles:
                        (out / partition).parent.mkdir(parents=True, exist_ok=True)
                        handles[partition] = (out / partition).open("w", encoding="utf-8")
                    handles[partition].write(line)
    finally:
        for f in handles.values():
            f.close()
    result = audit(out / "records.jsonl")
    result.update({"input_records": count, "duplicates_removed": count - len(written), "inputs": [{"path": str(p), "sha256": file_sha256(p)} for p in inputs], "partitions": sorted(str(p) for p in handles)})
    write_json(out / "manifest.json", result)
    write_json(out / "aliases.json", aliases)
    return result

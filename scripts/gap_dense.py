"""Secondary dense validation replay of every final gap-study checkpoint.

CUDA_VISIBLE_DEVICES=0 python -m scripts.gap_dense ROOT 0 GATE_SHA
Worker i handles int(run_id[3]) == i. Only train/validation text is loaded;
the test split is never opened. Fixed-window train and validation endpoints
must both replay exactly before the additional descriptive validation audit.
"""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import re
import time

from scripts.gap_data import load_data
from scripts import transfer_dense
from tdmodel import gap_engine as ge
from tdmodel.branching import _torch
from tdmodel.horizon_collect import now
from tdmodel.horizon_metrics import check, read
from tdmodel.trajectory_collect import file_sha, write_json


HELPER_SHA256 = "409931dae307a5dcdc902d4db85ca6f07b0cf7b294def8a0dcbeb59528ff8446"


def contract(root, worker, gate_sha):
    check(type(worker) is int and worker in (0, 1), "Worker must be 0 or 1")
    check(isinstance(gate_sha, str) and re.fullmatch(r"[0-9a-f]{64}", gate_sha), "Invalid gate digest")
    check(file_sha(root/"gate.json") == gate_sha, "Gate changed")
    gate, plan = read(root/"gate.json"), read(root/"plan.json")
    check(gate["plan"] == file_sha(root/"plan.json"), "Plan changed")
    check(gate["dense"] == file_sha(__file__), "Dense audit source changed")
    check(file_sha(transfer_dense.__file__) == HELPER_SHA256, "Dense helper changed")
    for path, digest in plan["sources"].items():
        check(file_sha(path) == digest, "Planned source changed: "+path)
    expected = {f"G{family:02d}{rep}{letter}" for family in range(16) for rep in (0, 1) for letter in "abcd"}
    check(isinstance(plan.get("rows"), dict) and set(plan["rows"]) == expected, "Expected all 128 planned runs")
    for rid, row in plan["rows"].items():
        check(isinstance(row, dict) and row.get("run_id") == rid, "Run identity mismatch")
        ge.config(row)
    check((root/"dense").is_dir(), "Dense directory must already exist")
    return plan, {rid:plan["rows"][rid] for rid in sorted(expected) if int(rid[3]) == worker}


def validate_data(plan, row, data, metadata):
    expected = plan["corpora"][row["dataset"]]
    check(set(data) == {"train", "validation"}, "Only train/validation data may be loaded")
    check(metadata["dataset"] == row["dataset"] and metadata["manifest_sha256"] == expected["manifest_sha256"]
          and metadata["source_sha256"] == expected["source_sha256"], "Dataset provenance mismatch")
    for split in ("train", "validation"):
        check(len(data[split]) == metadata[split]["bytes"] == expected["split_bytes"][split], "Dataset length mismatch")
    check(len(data["train"]) == row["train_bytes"], "Training size mismatch")


def bound_final(root, rid, row, gate_sha, plan_sha, metadata, worker):
    path = root/"final"/(rid+".json")
    record = read(path)
    check(record["row"] == row and record["gate"] == gate_sha and record["plan"] == plan_sha,
          "Final row/gate/plan mismatch")
    check(record["stage"] in ("hybrid", "llm_audit", "remaining"), "Expected a final continuation")
    check(record["data"] == metadata and record["gpu"] == str(worker), "Final data/device mismatch")
    for key in ("validation", "train"):
        values = record[key]
        check(isinstance(values, list) and len(values) == 21 and all(type(x) in (int, float)
              and math.isfinite(x) and x >= 0 for x in values), "Expected 21 finite "+key+" measurements")
    checkpoint = path.with_suffix(".pt")
    check(file_sha(checkpoint) == record["checkpoint_sha256"], "Final checkpoint changed")
    return record, checkpoint, file_sha(path)


def replay_endpoints(obj, record, row):
    check(obj.step == row["steps"], "Checkpoint is not terminal")
    check([p["value"] for p in obj.curve] == record["validation"], "Checkpoint validation curve mismatch")
    check([p["step"] for p in obj.curve] == [i*row["steps"]//20 for i in range(21)], "Checkpoint grid mismatch")
    cfg = obj.config
    check(cfg["training"]["batch_size"]*cfg["training"]["eval_batches"]*cfg["model"]["context_length"] == 8192,
          "Primary evaluation must score 8192 targets")
    validation, train = obj.evaluate(), obj.evaluate("train")
    check(math.isfinite(validation) and math.isfinite(train) and validation >= 0 and train >= 0,
          "Nonfinite replayed endpoint")
    check(validation == record["validation"][-1] and train == record["train"][-1],
          "Primary validation/train endpoint did not replay exactly")
    return validation, train


def audit_one(root, rid, row, gate_sha, plan, data, metadata, worker):
    output = root/"dense"/(rid+".json")
    check(not output.exists(), "Dense receipt exists; preserve it")
    started, begin = now(), time.monotonic()
    plan_sha, code = file_sha(root/"plan.json"), file_sha(__file__)
    validate_data(plan, row, data, metadata)
    record, checkpoint, final_sha = bound_final(root, rid, row, gate_sha, plan_sha, metadata, worker)
    torch = _torch()
    # Only trusted local checkpoints whose hashes match the final receipt.
    obj = ge.engine(ge.config(row), data, torch.load(checkpoint, map_location="cpu", weights_only=False))
    validation, train = replay_endpoints(obj, record, row)
    dense_begin = time.monotonic()
    result = transfer_dense.dense_loss(obj)
    dense_elapsed = time.monotonic()-dense_begin
    check(file_sha(checkpoint) == record["checkpoint_sha256"] and file_sha(checkpoint.with_suffix(".json")) == final_sha,
          "Final artifacts changed during audit")
    check(file_sha(root/"gate.json") == gate_sha and file_sha(root/"plan.json") == plan_sha
          and file_sha(__file__) == code and file_sha(transfer_dense.__file__) == HELPER_SHA256,
          "Audit bindings changed")
    receipt = dict(result, run_id=rid, row=row, status="completed", scope="secondary descriptive dense validation",
                   split="validation", unit="nats/byte", validation=validation, train=train, primary_exact=True,
                   primary_targets=8192, context_length=64, batch_size=8,
                   window_rule="starts 0,64,...; full 64-next-byte windows; disjoint scored targets",
                   checkpoint_sha256=record["checkpoint_sha256"], final_sha256=final_sha, gate=gate_sha,
                   plan=plan_sha, code=code, dense_helper_sha256=HELPER_SHA256, data=metadata,
                   worker=worker, gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), device=torch.cuda.get_device_name(),
                   torch=str(torch.__version__), cuda=torch.version.cuda, started=started, completed=now(),
                   elapsed_s=time.monotonic()-begin, dense_elapsed_s=dense_elapsed)
    write_json(output, receipt)
    print(now(), rid, "dense validation complete", flush=True)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("worker", type=int, choices=(0, 1))
    parser.add_argument("gate_sha")
    args = parser.parse_args(argv)
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == str(args.worker), "Worker/GPU mismatch")
    plan, rows = contract(args.root, args.worker, args.gate_sha)
    cache = {}
    for rid, row in rows.items():
        if row["dataset"] not in cache:
            cache[row["dataset"]] = load_data(row["dataset"])
        data, metadata = cache[row["dataset"]]
        audit_one(args.root, rid, row, args.gate_sha, plan, data, metadata, args.worker)


if __name__ == "__main__":
    main()

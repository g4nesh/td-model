"""Secondary dense validation of all 128 final reversal-study checkpoints.

CUDA_VISIBLE_DEVICES=0 python -m scripts.reversal_dense ROOT 0 GATE_SHA
The loader slices only training bytes. Validation remains the full held-out split;
test text is never loaded. Both fixed-window endpoints must replay exactly first.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import time

from scripts import gap_dense, reversal_collect, transfer_dense
from scripts.gap_stress_dense import bound_final, validate_data
from tdmodel import gap_engine as ge
from tdmodel.branching import _torch
from tdmodel.horizon_collect import now
from tdmodel.horizon_metrics import check, read
from tdmodel.trajectory_collect import file_sha, write_json

DENSE_HELPER_SHA256 = "409931dae307a5dcdc902d4db85ca6f07b0cf7b294def8a0dcbeb59528ff8446"
REPLAY_HELPER_SHA256 = "7860366f71128934e172210c840c8da44695e60692460ae84e2efc6b2c28c76e"


def _bindings(root, gate_sha):
    check(isinstance(gate_sha, str) and re.fullmatch(r"[0-9a-f]{64}", gate_sha), "Invalid gate digest")
    check(file_sha(root/"gate.json") == gate_sha, "Gate changed")
    gate, plan = read(root/"gate.json"), read(root/"plan.json")
    check(gate["plan"] == file_sha(root/"plan.json"), "Plan changed")
    check(plan["sources"]["scripts/reversal_dense.py"] == file_sha(__file__), "Dense source changed")
    check(plan["weights"] == file_sha(root/"weights.json"), "Weights binding changed")
    check(file_sha(transfer_dense.__file__) == DENSE_HELPER_SHA256, "Dense helper changed")
    check(file_sha(gap_dense.__file__) == REPLAY_HELPER_SHA256, "Endpoint replay helper changed")
    for path, digest in plan["sources"].items():
        check(file_sha(path) == digest, "Planned source changed: "+path)
    return plan


def contract(root, worker, gate_sha):
    root = Path(root)
    check(type(worker) is int and worker in (0, 1), "Worker must be 0 or 1")
    plan = _bindings(root, gate_sha)
    checked, _ = reversal_collect.validate(root, "finish", gate_sha)
    check(checked == plan, "Collector validation changed the plan")
    expected = {f"R{family:02d}{rep}{letter}" for family in range(16) for rep in (0, 1) for letter in "abcd"}
    check(set(plan["rows"]) == expected, "Expected all 128 reversal runs")
    check((root/"dense").is_dir(), "Dense directory must already exist")
    return plan, {rid: plan["rows"][rid] for rid in sorted(expected) if int(rid[3]) == worker}


def audit_one(root, rid, row, gate_sha, plan, data, metadata, worker):
    root = Path(root)
    output = root/"dense"/(rid+".json")
    check(not output.exists(), "Dense receipt exists; preserve it")
    started, begin = now(), time.monotonic()
    check(_bindings(root, gate_sha) == plan, "Plan differs from audit input")
    check(int(rid[3]) == worker and plan["rows"][rid] == row, "Wrong worker or planned row")
    plan_sha, code = file_sha(root/"plan.json"), file_sha(__file__)
    validate_data(plan, row, data, metadata)
    record, checkpoint, final_sha = bound_final(root, rid, row, gate_sha, plan_sha, metadata, worker)
    torch = _torch()
    obj = ge.engine(ge.config(row), data, torch.load(checkpoint, map_location="cpu", weights_only=False))
    validation, train = gap_dense.replay_endpoints(obj, record, row)
    dense_begin = time.monotonic()
    result = transfer_dense.dense_loss(obj)
    dense_elapsed = time.monotonic()-dense_begin
    check(file_sha(checkpoint) == record["checkpoint_sha256"] and file_sha(checkpoint.with_suffix(".json")) == final_sha,
          "Final artifacts changed during audit")
    check(_bindings(root, gate_sha) == plan and file_sha(__file__) == code, "Audit bindings changed")
    receipt = dict(result, run_id=rid, row=row, status="completed", scope="secondary descriptive dense validation",
                   split="validation", unit="nats/byte", validation=validation, train=train, primary_exact=True,
                   primary_targets=8192, context_length=64, batch_size=8,
                   window_rule="starts 0,64,...; full 64-next-byte windows; disjoint scored targets",
                   checkpoint_sha256=record["checkpoint_sha256"], final_sha256=final_sha, gate=gate_sha,
                   plan=plan_sha, code=code, dense_helper_sha256=DENSE_HELPER_SHA256,
                   replay_helper_sha256=REPLAY_HELPER_SHA256, data=metadata,
                   worker=worker, gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), device=torch.cuda.get_device_name(),
                   torch=str(torch.__version__), cuda=torch.version.cuda, started=started, completed=now(),
                   elapsed_s=time.monotonic()-begin, dense_elapsed_s=dense_elapsed)
    write_json(output, receipt)
    print(now(), rid, "reversal dense validation complete", flush=True)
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
        key = (row["dataset"], row["train_bytes"])
        if key not in cache:
            cache[key] = reversal_collect.load_subset(row)
        data, metadata = cache[key]
        audit_one(args.root, rid, row, args.gate_sha, plan, data, metadata, args.worker)


if __name__ == "__main__":
    main()

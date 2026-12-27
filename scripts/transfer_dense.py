"""Secondary dense validation audit; never evaluates or opens the test split.

CUDA_VISIBLE_DEVICES=0 python -m scripts.transfer_dense ROOT 0 GATE_SHA
Worker 0 audits panels A/B; worker 1 audits C/D. Every final checkpoint is
restored and its primary fixed-window endpoint must reproduce exactly before
the dense audit. The additional metric is descriptive, not a replacement for
the registered primary endpoint. Outputs are exclusive, one receipt per run.
"""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import re
import time

from scripts.transfer_data import load_data
from tdmodel import transfer_engine as te
from tdmodel.branching import _torch
from tdmodel.horizon_collect import now
from tdmodel.horizon_metrics import check, read
from tdmodel.trajectory_collect import file_sha, write_json


CONTEXT = 64
BATCH = 8


def windows(length):
    """Disjoint 64-byte input/target windows; adjacent windows share no targets."""
    check(type(length) is int and length >= CONTEXT+1, "Validation needs at least 65 bytes")
    return range(0, ((length-1)//CONTEXT)*CONTEXT, CONTEXT)


def contract(root, worker, gate_sha):
    check(type(worker) is int and worker in (0, 1), "Worker must be 0 or 1")
    check(isinstance(gate_sha, str) and re.fullmatch(r"[0-9a-f]{64}", gate_sha), "Invalid gate digest")
    check(file_sha(root/"gate.json") == gate_sha, "Gate changed")
    gate, plan = read(root/"gate.json"), read(root/"plan.json")
    plan_sha = file_sha(root/"plan.json")
    check(gate["plan"] == plan_sha, "Plan changed")
    expected = {panel+str(i) for panel in "ABCD" for i in range(1, 7)}
    check(isinstance(plan.get("rows"), dict) and set(plan["rows"]) == expected, "Expected all 24 planned runs")
    for rid, row in plan["rows"].items():
        check(isinstance(row, dict) and row.get("run_id") == rid, "Run identity mismatch")
        te.config(row)  # Validate the known architecture/configuration contract without Torch.
    check((root/"dense").is_dir(), "Dense receipt directory must already exist")
    panels = "AB" if worker == 0 else "CD"
    return plan_sha, {rid:plan["rows"][rid] for rid in sorted(expected) if rid[0] in panels}


def bound_final(root, rid, row, gate_sha):
    path = root/"final"/(rid+".json")
    record = read(path)
    check(record["row"] == row and record["gate"] == gate_sha, "Final row or gate mismatch")
    if "status" in record:
        check(record["status"] == "completed", "Final run did not complete")
    loss = record["loss"]
    check(isinstance(loss, list) and len(loss) == 21 and all(type(x) in (int, float)
          and math.isfinite(x) and x >= 0 for x in loss), "Expected 21 finite nonnegative final losses")
    checkpoint = path.with_suffix(".pt")
    check(file_sha(checkpoint) == record["checkpoint_sha256"], "Final checkpoint changed")
    return record, checkpoint, file_sha(path)


def dense_loss(obj):
    """Mean per target byte over full non-overlapping windows, in eval mode."""
    torch = _torch()
    check(obj.config["model"]["context_length"] == CONTEXT, "Dense audit requires context 64")
    starts = windows(len(obj.data["validation"]))
    was_training = obj.model.training
    obj.model.eval()
    total = 0.
    try:
        with torch.no_grad():
            for offset in range(0, len(starts), BATCH):
                x, y = obj._batch("validation", starts[offset:offset+BATCH])
                losses = torch.nn.functional.cross_entropy(obj.model(x).reshape(-1, 256), y.reshape(-1), reduction="none")
                amount = float(losses.sum(dtype=torch.float64))
                check(math.isfinite(amount) and amount >= 0, "Nonfinite dense validation loss")
                total += amount
    finally:
        obj.model.train(was_training)
    count = len(starts)*CONTEXT
    value = total/count
    check(math.isfinite(value) and value >= 0, "Invalid dense mean")
    return dict(loss=value, count=count, chunks=len(starts), validation_bytes=len(obj.data["validation"]),
                excluded_initial_bytes=1, excluded_trailing_bytes=(len(obj.data["validation"])-1)%CONTEXT)


def audit_one(root, rid, row, gate_sha, plan_sha, data, metadata, worker):
    output = root/"dense"/(rid+".json")
    check(not output.exists(), "Dense receipt already exists; preserve it")
    started, begin = now(), time.monotonic()
    record, checkpoint, record_sha = bound_final(root, rid, row, gate_sha)
    torch = _torch()
    # Only hash-checked locally produced trusted checkpoints are deserialized.
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    obj = te.engine(te.config(row), data, state)
    check(obj.step == row["steps"], "Checkpoint is not terminal")
    check([point["value"] for point in obj.curve] == record["loss"], "Checkpoint curve differs from final receipt")
    check([point["step"] for point in obj.curve] == [i*row["steps"]//20 for i in range(21)],
          "Final checkpoint observation grid changed")
    check(obj.config["training"]["batch_size"]*obj.config["training"]["eval_batches"] == 32,
          "Expected primary 32-window evaluation")
    primary = obj.evaluate("validation")
    check(primary == record["loss"][-1], "Primary endpoint did not replay exactly")
    dense_begin = time.monotonic()
    result = dense_loss(obj)
    dense_elapsed = time.monotonic()-dense_begin
    check(file_sha(checkpoint) == record["checkpoint_sha256"] and file_sha(root/"final"/(rid+".json")) == record_sha,
          "Source artifacts changed during audit")
    check(file_sha(root/"gate.json") == gate_sha and file_sha(root/"plan.json") == plan_sha,
          "Study binding changed during audit")
    receipt = dict(result, run_id=rid, row=row, status="completed", scope="secondary descriptive validation audit",
                   unit="nats/byte", split="validation", context_length=CONTEXT, batch_size=BATCH,
                   window_rule="starts 0,64,...; complete 64-next-byte targets only; no overlapping targets",
                   primary_loss=primary, primary_exact=True, primary_windows=32,
                   gate=gate_sha, plan=plan_sha, checkpoint_sha256=record["checkpoint_sha256"], final_sha256=record_sha,
                   data=metadata, source_sha256={"scripts/transfer_dense.py":file_sha(__file__),
                       "tdmodel/transfer_engine.py":file_sha(te.__file__),
                       "scripts/transfer_data.py":file_sha(Path(__file__).with_name("transfer_data.py"))},
                   worker=worker, gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), device=torch.cuda.get_device_name(),
                   torch=str(torch.__version__), cuda=torch.version.cuda, started=started, finished=now(),
                   elapsed_s=time.monotonic()-begin, dense_elapsed_s=dense_elapsed)
    write_json(output, receipt)
    print(rid, "dense validation complete", flush=True)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("worker", type=int, choices=(0, 1))
    parser.add_argument("gate_sha")
    args = parser.parse_args(argv)
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == str(args.worker), "Worker/GPU assignment mismatch")
    plan_sha, rows = contract(args.root, args.worker, args.gate_sha)
    cached = {}
    for rid, row in rows.items():
        if row["dataset"] not in cached:
            cached[row["dataset"]] = load_data(row["dataset"])
        data, metadata = cached[row["dataset"]]
        audit_one(args.root, rid, row, args.gate_sha, plan_sha, data, metadata, args.worker)


if __name__ == "__main__":
    main()

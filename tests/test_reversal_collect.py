"""CPU-only design, receipt and audit checks for the two-wave reversal pilot."""
from collections import Counter
from itertools import product
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import reversal_collect as rc, reversal_dense as dense
from scripts.transfer_data import sha256
from tdmodel.horizon_metrics import read
from tdmodel.trajectory_collect import file_sha, write_json


def test_fixed_matched_design_and_equal_worker_load():
    rng = random.getstate()
    panels, rows = rc.design()
    assert random.getstate() == rng and rc.design() == (panels, rows)
    assert len(panels) == 32 and len(rows) == 128
    assert {r["seed"] for r in rows.values()} == set(range(620000, 620032))
    assert rc.SIZES == (65536, 131072, 262144, 524288)
    for j, (arch, book, steps, passes) in enumerate(product(rc.ARCH, rc.CORPORA, (2560, 5120), (5, 20))):
        for rep in (0, 1):
            panel = f"R{j:02d}{rep}"
            assert panels[panel] == [panel+letter for letter in "abcd"]
            assert {rows[r]["lr"] for r in panels[panel]} == {.00167, .00260, .00410, .00640}
            for rid in panels[panel]:
                row = rows[rid]
                assert (row["architecture"], row["dataset"], row["steps"]) == (arch, book, steps)
                assert (row["width"], row["wd"], row["schedule"]) == (128, .075, "cosine")
                assert row["seed"] == 620000+2*j+rep
                assert row["train_bytes"] * passes == steps * 512
                cfg = rc.ge.config(row, device="cpu")
                assert cfg["data"]["name"] == book and cfg["data"]["train_bytes"] == row["train_bytes"]
    work = rc.allocation(dict(panels=panels, rows=rows))
    assert len(work) == 8 and Counter(sum(work, [])) == Counter(rows.keys())
    for index, batch in enumerate(work):
        assert len(batch) == 16 and all(int(rid[3]) == index//4 for rid in batch)
        assert {rows[r]["architecture"] for r in batch} == set(rc.ARCH)
        assert {rows[r]["dataset"] for r in batch} == set(rc.CORPORA)
        assert Counter(rows[r]["train_bytes"] for r in batch) == {s: 4 for s in rc.SIZES}
        assert sum(rows[r]["steps"] for r in batch) == 61440


def fake_data(row):
    size = row["train_bytes"]
    data = {"train": np.zeros(size, dtype=np.int64), "validation": np.zeros(300, dtype=np.int64)}
    meta = dict(dataset=row["dataset"], manifest_sha256="1"*64, source_sha256="2"*64, unit="byte")
    for split, values in data.items():
        meta[split] = dict(bytes=len(values), sha256=sha256(bytes(len(values))), path="/local/"+split)
    return data, meta


@pytest.fixture
def root(tmp_path, monkeypatch):
    prior = Path("reports/gap-match-2026-12-27/weights.json")
    assert file_sha(prior) == rc.WEIGHTS_SHA256
    (tmp_path/"weights.json").write_bytes(prior.read_bytes())
    protocol = tmp_path/"protocol.md"
    protocol.write_text("fixture")
    monkeypatch.setattr(rc, "PROTOCOL", protocol)
    monkeypatch.setattr(rc, "SOURCES", ("scripts/reversal_collect.py", "scripts/reversal_dense.py"))
    monkeypatch.setattr(rc, "load_subset", fake_data)
    monkeypatch.setattr(rc, "audit_dataset", lambda name: dict(dataset=name, status="passed",
        manifest_sha256="1"*64, source_sha256="2"*64, split_bytes=dict(train=600000, validation=300)))
    for gpu, arch, width in product(range(2), rc.ARCH, rc.ge.WIDTHS):
        path = tmp_path/f"preflight/{gpu}/{arch}-{width}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        cp = path.with_suffix(".pt")
        cp.write_bytes(b"synthetic preflight")
        write_json(path, dict(status="passed", gpu=str(gpu), atol=0, engine=file_sha(rc.ge.__file__),
            parameters=rc.ge.parameters(arch, width), curve=[dict(value=4.), dict(value=3.)],
            checks=["resume", "A-B-A", "parent", "gradients", "snapshot", "train-eval"],
            config=dict(model=dict(width=width, layers=2), metadata=dict(architecture=arch)),
            checkpoint_sha256=file_sha(cp)))
    rc.main([str(tmp_path), "plan"])
    return tmp_path


def seal(root, invalid=False):
    order = read(root/"plan.json")["panels"]
    if invalid:
        order["R000"] = order["R001"]
    write_json(root/"gate.json", dict(plan=file_sha(root/"plan.json"), rankings=dict(fixture=order)))
    return file_sha(root/"gate.json")


def test_plan_and_worker_cli_reuse_training_with_verified_size(root, monkeypatch):
    sha = file_sha(root/"plan.json")
    plan, prefix = rc.validate(root, "prefix", sha)
    assert len(plan["profiles"]) == 8 and set(plan["corpora"]) == {"moby", "middle"}
    assert set(plan["corpora"]["moby"]["subsets"]) == {str(size) for size in rc.SIZES}
    assert "path" not in plan["corpora"]["middle"]["validation"]
    assert rc.validate(root, "finish", seal(root)) == (plan, prefix)
    seen = []
    monkeypatch.setattr(rc.gap_collect, "train", lambda _, row, stage, sha, data, meta:
                        seen.append((row["run_id"], len(data["train"]), stage)))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    rc.main([str(root), "prefix", sha, "5"])
    assert seen == [(rid, plan["rows"][rid]["train_bytes"], "prefix") for rid in prefix[5]]
    with pytest.raises(ValueError, match="device"):
        rc.worker(root, "prefix", sha, 1)
    with pytest.raises(FileExistsError):
        rc.main([str(root), "plan"])


@pytest.mark.parametrize("path", ["weights.json", "preflight/1/ema_ssm-192.pt", "protocol.md"])
def test_bound_input_changes_block_training(root, path):
    (root/path).write_bytes(b"changed")
    with pytest.raises(ValueError):
        rc.validate(root, "prefix", file_sha(root/"plan.json"))


def test_cross_panel_rank_and_gate_drift_rejected(root):
    sha = seal(root, invalid=True)
    with pytest.raises(ValueError, match="ranked candidates"):
        rc.validate(root, "finish", sha)
    (root/"gate.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest"):
        rc.validate(root, "finish", sha)


def test_wave_preserves_failed_workers_and_log_files(root, monkeypatch):
    launched = []

    def spawn(cmd, **kwargs):
        launched.append((cmd[2], kwargs["env"]["CUDA_VISIBLE_DEVICES"]))
        if len(launched) == 2:
            raise OSError("synthetic launch failure")
        return SimpleNamespace(wait=lambda: 0)

    sha = file_sha(root/"plan.json")
    monkeypatch.setattr(rc.subprocess, "Popen", spawn)
    with pytest.raises(ValueError, match="failed"):
        rc.wave(root, "prefix", sha)
    assert launched == [("scripts.reversal_collect", str(i//4)) for i in range(8)]
    receipt = read(root/"prefix-wave.json")
    assert receipt["codes"] == [0, -1, 0, 0, 0, 0, 0, 0]
    assert receipt["launch_errors"]["1"] == "synthetic launch failure"
    with pytest.raises(ValueError, match="Preserve"):
        rc.wave(root, "prefix", sha)


def test_dense_covers_all_128_and_rejects_wrong_worker(root, monkeypatch):
    (root/"dense").mkdir()
    gate = seal(root)
    plan, left = dense.contract(root, 0, gate)
    _, right = dense.contract(root, 1, gate)
    assert len(left) == len(right) == 64 and left | right == plan["rows"]
    assert all(i[3] == "0" for i in left) and all(i[3] == "1" for i in right)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    with pytest.raises(ValueError, match="GPU"):
        dense.main([str(root), "0", gate])
    seen = []
    monkeypatch.setattr(dense, "audit_one", lambda *args: seen.append((args[1], len(args[5]["train"]))))
    dense.main([str(root), "1", gate])
    assert seen == [(rid, row["train_bytes"]) for rid, row in right.items()]


@pytest.mark.parametrize("rid", ["R010a", "R030b"])
def test_dense_endpoint_replay_then_exclusive_receipt(root, rid, monkeypatch):
    (root/"dense").mkdir()
    (root/"final").mkdir()
    gate = seal(root)
    plan = read(root/"plan.json")
    row = plan["rows"][rid]
    data, meta = fake_data(row)
    steps = row["steps"]
    cp = root/"final"/(rid+".pt")
    cp.write_bytes(b"synthetic checkpoint")
    record = dict(row=row, gate=gate, plan=file_sha(root/"plan.json"), stage="finish", data=meta,
                  gpu="0", validation=[2.]*21, train=[1.]*21, checkpoint_sha256=file_sha(cp),
                  updates=4*steps//5, targets=4*steps//5*512)
    write_json(cp.with_suffix(".json"), record)
    fake = SimpleNamespace(load=lambda *a, **kw: {}, cuda=SimpleNamespace(get_device_name=lambda: "fixture"),
                           __version__="fixture", version=SimpleNamespace(cuda=None))
    obj = SimpleNamespace(step=steps, curve=[dict(step=i*steps//20, value=2.) for i in range(21)],
                          config=rc.ge.config(row, device="cpu"), evaluate=lambda split="validation": 2.)
    monkeypatch.setattr(dense, "_torch", lambda: fake)
    monkeypatch.setattr(dense.ge, "engine", lambda *a, **kw: obj)
    monkeypatch.setattr(dense.transfer_dense, "dense_loss", lambda obj: dict(loss=1.9, count=256))
    args = root, rid, row, gate, plan, data, meta, 0
    with pytest.raises(ValueError, match="replay"):
        dense.audit_one(*args)
    obj.evaluate = lambda split="validation": record[split][-1]
    receipt = dense.audit_one(*args)
    assert receipt["primary_exact"] and receipt["validation"] == 2 and receipt["train"] == 1
    assert receipt["count"] == 256 and receipt["loss"] == 1.9
    with pytest.raises(ValueError, match="preserve"):
        dense.audit_one(*args)

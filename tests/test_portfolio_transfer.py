"""Verify C/D schedules, the shared forecast barrier, and worker isolation without launching GPUs."""
from copy import deepcopy
from pathlib import Path
import json

import pytest

from scripts import gap_collect, long_text, portfolio_run as pr, portfolio_text, portfolio_transfer as tr
from tdmodel import gap_engine, portfolio_engine, portfolio_trajectory as pt


@pytest.fixture(scope="module")
def fitted():
    return tr.fit()


@pytest.mark.parametrize("series,archs,text,width,horizon,passes,first,count", [
    ("C", portfolio_engine.ARCH, portfolio_text, 128, 3200, {5, 20}, 740000, 128),
    ("D", ("causal_mixer", "ema_ssm"), long_text, 192, 10240, {10, 40}, 750000, 64),
])
def test_transfer_cells_and_wave_budget(series, archs, text, width, horizon, passes, first, count):
    panels, rows = tr.design(series)
    assert tr.corpus(series) is text
    assert len(panels)*4 == len(rows) == count
    assert {r["architecture"] for r in rows.values()} == set(archs)
    assert {r["dataset"] for r in rows.values()} == set(text.CORPORA)
    assert {r["width"] for r in rows.values()} == {width}
    assert {r["steps"] for r in rows.values()} == {horizon}
    assert {512*horizon/r["train_bytes"] for r in rows.values()} == passes
    assert {r["seed"] for r in rows.values()} == set(range(first, first+count//4))
    for ids in panels.values():
        assert tuple(sorted(rows[i]["lr"] for i in ids)) == pr.RATES
        assert len({(rows[i]["seed"], rows[i]["dataset"], rows[i]["architecture"],
                     rows[i]["train_bytes"]) for i in ids}) == 1
        r = rows[ids[0]]
        assert r["train_bytes"] <= text.expected_manifest(r["dataset"])["files"]["train.txt"]["bytes"]
    plan = dict(panels=panels, rows=rows)
    gate = dict(rankings=dict(reversal_split=panels))
    batches = {}
    for stage in pr.STAGES:
        work = pr.allocation(plan, stage, gate)
        assert len({len(w) for w in work}) == 1
        assert all(all(int(i[-2]) == idx//4 for i in w) for idx, w in enumerate(work))
        batches[stage] = sum(work, [])
    assert sorted(batches["prefix"]) == sorted(batches["test"]) == sorted(rows)
    assert sorted(batches["selected"]+batches["rest"]) == sorted(rows)
    assert (len(batches["prefix"])+4*len(batches["selected"]))/(count*5) == .6


@pytest.mark.parametrize("series", ["C", "D"])
def test_path_orders_and_unchanged_primary(fitted, series):
    panels, rows = tr.design(series)
    for ids in panels.values():
        panel = {i: dict(train=[5.7, 2.2, 2.0, 1.95, 1.9],
                         validation=[5.7, 2.2, 2.1, 2.04, 2.03+j*.003],
                         **{k: rows[i][k] for k in pr.gf.INPUT_KEYS-{"train", "validation"}})
                 for j, i in enumerate(ids)}
        arch = rows[ids[0]]["architecture"]
        before = deepcopy(panel)
        base, _ = pr.rank(fitted, panel, arch)
        result, estimates = tr.rank(fitted, panel, arch)
        assert panel == before
        assert base == {k: result[k] for k in base}
        assert set(result)-base.keys() == set(pt.METHODS) | {"traj_consensus", "traj_tail4"}
        by_rate = sorted(ids, key=lambda i: panel[i]["lr"])
        paths = {i: estimates[i]["paths"] for i in ids}
        for method in pt.METHODS:
            assert all(len(paths[i][method]) == 16 for i in ids)
            assert result[method] == sorted(by_rate, key=lambda i: paths[i][method][-1])
        assert result["traj_tail4"] == sorted(by_rate, key=lambda i: sum(paths[i][pt.PRIMARY][-4:]))
        assert result["traj_consensus"] == sorted(
            by_rate, key=lambda i: sum(result[m].index(i) for m in pt.MEMBERS))
    panel[ids[0]]["train"].append(1.25)
    with pytest.raises(ValueError):
        tr.rank(fitted, panel, arch)


@pytest.mark.parametrize("series,backend", [("C", portfolio_engine), ("D", gap_engine)])
def test_launcher_and_worker_leave_old_bindings_intact(series, backend, monkeypatch, tmp_path):
    folder = tmp_path/series
    folder.mkdir()
    initial = pr.ge, gap_collect.ge, pr.text, pr.prepare, pr.rank, pr.wave
    tr.write_json(folder/"plan.json", dict(sources=list(tr.SOURCES), corpora=list(tr.corpus(series).CORPORA)))

    def stub_run(path):
        assert path == folder and (pr.prepare, pr.rank, pr.wave) == (tr.prepare, tr.rank, tr.wave)

    def stub_worker(path, stage, idx, digest):
        assert path == folder and pr.ge is gap_collect.ge is backend and pr.text is tr.corpus(series)
        raise RuntimeError("interrupted")

    monkeypatch.setattr(pr, "run", stub_run)
    monkeypatch.setattr(pr, "worker", stub_worker)
    tr.run(folder)
    with pytest.raises(RuntimeError, match="interrupted"):
        tr.worker(folder, "prefix", 1, "digest")
    assert initial == (pr.ge, gap_collect.ge, pr.text, pr.prepare, pr.rank, pr.wave)


def test_source_set_and_transfer_profiles(tmp_path, monkeypatch):
    assert set(pr.SOURCES) < set(tr.SOURCES)
    assert all(Path(name).is_file() for name in tr.SOURCES)
    assert len(tr.SOURCES) == len(set(tr.SOURCES))
    monkeypatch.setattr(pr, "profiles", lambda root: {"original": "abc"})
    for gpu in ("0", "1"):
        directory = tmp_path/"transfer-profile"/gpu
        directory.mkdir(parents=True)
        for arch in portfolio_engine.ARCH:
            path = directory/f"{arch}-128.json"
            path.with_suffix(".pt").write_bytes(b"fixture")
            tr.write_json(path, dict(status="passed", gpu=gpu, atol=0, engine=tr.file_sha(portfolio_engine.__file__),
                                     parameters=portfolio_engine.parameters(arch, 128),
                                     config=dict(model=dict(width=128, layers=2), metadata=dict(architecture=arch),
                                                 precision="float32"),
                                     checks=["resume", "A-B-A", "parent", "gradients", "snapshot", "train-eval"],
                                     curve=[{"value": 4.0}, {"value": 3.0}],
                                     checkpoint_sha256=tr.file_sha(path.with_suffix(".pt"))))
    result = tr.profiles(tmp_path)
    assert len(result) == 5 and result["original"] == "abc"
    path.with_suffix(".pt").write_bytes(b"tamper")
    with pytest.raises(ValueError, match="profile"):
        tr.profiles(tmp_path)


def test_prefix_wave_uses_transfer_cli(tmp_path, monkeypatch):
    folder = tmp_path/"D"
    (folder/"logs").mkdir(parents=True)
    panels, rows = tr.design("D")
    plan = dict(panels=panels, rows=rows)
    tr.write_json(folder/"plan.json", plan)
    launched = []

    class Process:
        def __init__(self, command, stdout, stderr, env):
            assert command[1:5] == ["-m", "scripts.portfolio_transfer", str(folder), "prefix"]
            assert env["CUDA_VISIBLE_DEVICES"] == str(int(command[5])//4)
            assert env["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
            launched.append(command[5])

        def wait(self):
            return 0

    monkeypatch.setattr(tr.subprocess, "Popen", Process)
    tr.wave(folder, "prefix", plan)
    assert launched == [str(i) for i in range(8)]
    log = json.loads((folder/"prefix-wave.json").read_text())
    assert log["codes"] == [0]*8 and log["work"] == pr.allocation(plan, "prefix")

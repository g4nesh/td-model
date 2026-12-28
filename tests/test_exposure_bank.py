"""Plan, data routing, restart and phase isolation checks without a GPU."""
import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from scripts import agent_bank as original, exposure_bank as eb, exposure_text as books
from tdmodel.trajectory_collect import file_sha, write_json


def test_complete_bank_and_matched_design():
    assert eb.CORPORA == eb.shard(0) + eb.shard(1)
    assert (len(set(eb.CORPORA)), len(eb.RATES), eb.WIDTH, eb.STEPS) == (36, 24, 320, 6400)
    seeds, run_ids = {}, set()
    for gpu in (0, 1):
        jobs = eb._assignment(gpu)
        assert jobs == eb._assignment(gpu)
        assert len(jobs) == 432
        for d in eb.shard(gpu):
            meta = eb.metadata(d)
            assert meta["seed_index"] == gpu
            assert d == f"{meta['book']}-{meta['train_bytes']//1000}k-s{gpu}"
            assert eb.text.SOURCES[d] == books.SOURCES[meta["book"]]
            assert eb.text.expected_manifest(d) == books.expected_manifest(meta["book"])
            pair = (eb.row(d, 0)["seed"], eb.row(d, 0, True)["seed"])
            assert seeds.setdefault((meta["book"], gpu), pair) == pair
            rows = [r for r in jobs if r["dataset"] == d]
            assert sorted(r["lr"] for r in rows) == list(eb.RATES)
            assert all(r["train_bytes"] == meta["train_bytes"] and r["seed"] == pair[0]
                       and r["parameters"] == 1825280 for r in rows)
            run_ids.update(r["run_id"] for r in rows)
            for i in range(len(eb.RATES)):
                assert eb.row(d, i, True) == dict(eb.row(d, i), seed=pair[1])
    assert len({s for pair in seeds.values() for s in pair}) == 24
    assert len(run_ids) == 864


def test_deploy_reuses_rates_only_within_context():
    plan = {d: {"a": 10, "b": 0, "c": 10} for d in eb.CORPORA}
    assert eb._assignment(0, plan) == [eb.row(d, i, True) for d in eb.shard(0) for i in (0, 10)]
    # Fail closed even when the invalid choice is on the opposite GPU.
    for invalid in ({"a": 0}, {"a": 0, "b": 0, "c": True}, {"a": 0, "b": 0, "c": 24}):
        with pytest.raises(ValueError):
            eb._assignment(0, {**plan, eb.CORPORA[-1]: invalid})
    del plan[eb.CORPORA[-1]]
    with pytest.raises(ValueError):
        eb._assignment(0, plan)
    with pytest.raises(ValueError):
        eb.shard(False)
    with pytest.raises(ValueError):
        eb.row(books.CORPORA[0], 0)


def test_scoped_binding_and_data_routing(monkeypatch):
    prior = vars(original).copy()
    load_test = Mock()
    subset = Mock()
    monkeypatch.setattr(books, "load_test", load_test)
    monkeypatch.setattr(books, "load_subset", subset)
    with pytest.raises(RuntimeError, match="simulated failure"):
        with eb.binding() as bank:
            assert bank is original and bank._assignment(0) == eb._assignment(0)
            assert set(bank.SOURCES) >= {"scripts/exposure_text.py", "scripts/exposure_bank.py"}
            r = bank.row("amaro-60k-s1", 7)
            bank.text.load_subset(r)
            subset.assert_called_once_with(dict(r, dataset="amaro"))
            with pytest.raises(ValueError, match="Prefix"):
                bank.text.load_subset(dict(r, train_bytes=180000))
            load_test.assert_not_called()
            with eb.binding():
                bank.text.load_test(r["dataset"])
            load_test.assert_called_once_with("amaro")
            assert bank.row is eb.row
            raise RuntimeError("simulated failure")
    assert all(getattr(original, k) is v for k, v in prior.items())


def test_frozen_plan_and_deployment_gate(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(original, "_profiles", lambda *_: {"0": "profile0", "1": "profile1"})
    test = Mock()
    monkeypatch.setattr(books, "load_test", test)
    path = tmp_path / "freeze.json"
    hashes = {f: file_sha(Path(__file__).resolve().parents[1] / f) for f in eb.SOURCES}
    freeze = dict(rows=[eb.row(d, 0) for d in eb.CORPORA], rates=list(eb.RATES), sha256=hashes)
    path.write_text(json.dumps(dict(freeze, rows=freeze["rows"][:-1])))
    with pytest.raises(ValueError, match="Frozen exposure plan"):
        eb.run(tmp_path, "search", 0)
    path.write_text(json.dumps(dict(freeze, sha256={**hashes, "scripts/exposure_bank.py": "changed"})))
    with pytest.raises(ValueError, match="Frozen source"):
        eb.run(tmp_path, "search", 0)
    path.write_text(json.dumps(freeze))
    with eb.binding() as bank:
        worker = bank.train.Worker(tmp_path / "search")
        worker.root.mkdir()
        for gpu in (0, 1):
            jobs, plan = bank._plan(tmp_path, "search", gpu, worker)
            assert plan["sources"] == hashes
            assert jobs == eb._assignment(gpu)
            with pytest.raises(FileNotFoundError):
                bank._plan(tmp_path, "deploy", gpu, worker)
            receipt = dict(plan, records={r["run_id"]: {} for r in jobs}, status="completed")
            write_json(worker.root / f"complete{gpu}.json", receipt)
        with pytest.raises(FileNotFoundError):
            bank._plan(tmp_path, "deploy", 0, worker)
        choices = {d: {"a": 5, "b": 5} for d in eb.CORPORA}
        write_json(tmp_path / "choices.json", dict(freeze=file_sha(path), selected=choices))
        jobs, plan = bank._plan(tmp_path, "deploy", 0, worker)
        assert len(jobs) == 18 and plan["binding"] == file_sha(tmp_path / "choices.json")
        assert jobs == eb._assignment(0, choices)
    test.assert_not_called()


def test_recovery_preserves_first_attempt(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with eb.binding() as bank:
        worker = bank.train.Worker(tmp_path / "search", "cpu")
        job = bank.row(bank.CORPORA[0], 0)
        binding = "1" * 64
        data = dict(train=np.arange(job["train_bytes"]) % 250, validation=np.arange(1024) % 251)
        cfg, _ = bank.train._prepare(job, data, worker.device)
        marker = worker.root / "final" / (job["run_id"] + ".attempt.json")
        marker.parent.mkdir(parents=True)
        write_json(marker, dict(status="started", row=job, config=cfg, sources=worker.sources,
                                gpu="0", binding=binding, stage="full"))
        digest = file_sha(marker)
        with pytest.raises(ValueError, match="Changed attempt"):
            bank._recover(worker, job, data, "final", "2" * 64)
        assert bank._recover(worker, job, data, "final", binding) is False
        archive = worker.root / "interrupted" / "final" / job["run_id"]
        assert file_sha(archive / marker.name) == digest and not marker.exists()
        assert json.loads((archive / "event.json").read_text())["incurred_s"] is None

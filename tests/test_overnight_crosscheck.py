"""Synthetic checks only. Reuse the queue's fake devices with no CUDA or corpus data."""
import json
import math

import numpy as np
import pytest

from scripts import overnight_crosscheck as check, overnight_dev as dev, overnight_queue as q
from tests.test_overnight_queue import Clock, FakeLive


def synthetic_run(root, monkeypatch):
    clock = Clock()
    for module in (q, dev):
        monkeypatch.setattr(module, "ROOT", root)
    monkeypatch.setattr(q, "time", clock)
    monkeypatch.setattr(q, "parallel", clock.parallel)
    monkeypatch.setattr(q.engine, "Live", FakeLive)
    monkeypatch.setattr(q.engine, "preflight", clock.profile)
    monkeypatch.setattr(q.engine.train, "_sync", lambda _: None)
    monkeypatch.setattr(q.stats, "DRAWS", 25)
    catalog = {}
    for code, w in enumerate(q.books.CORPORA):
        catalog[w] = dict(
            partition="development" if code < 12 else "confirmation",
            prefix_sha256={str(n): check._sha(bytes([code])*n) for n in q.books.TRAIN_BYTES},
            split_files=dict(validation=dict(sha256=check._sha(bytes([code+50])*257)),
                             test=dict(sha256=check._sha(bytes([code+100])*258), bytes=258)))

    def subset(c):
        code = q.books.CORPORA.index(c["dataset"])
        return dict(train=np.full(c["train_bytes"], code, dtype=np.uint8),
                    validation=np.full(257, code+50, dtype=np.uint8)), {}

    monkeypatch.setattr(q.books, "load_subset", subset)
    monkeypatch.setattr(q.books, "load_test", lambda w: np.full(258, q.books.CORPORA.index(w)+100, dtype=np.uint8))
    monkeypatch.setattr(check, "_catalog", lambda _: catalog)
    q.save(root/"freeze.json", q.contract("0"*40))
    monkeypatch.setattr(check, "FREEZE_SHA", q.sha(root/"freeze.json"))
    for clock.gpu in (0, 1):
        dev.preflight(clock.gpu)
    for clock.gpu in (0, 1):
        dev.development(clock.gpu)
    q.run()


def test_full_synthetic_chain_and_tampering(tmp_path, monkeypatch):
    synthetic_run(tmp_path, monkeypatch)
    stats = q.stats.summarize(q.results(), controls=(*q.stats.CONTROLS, "patience6"))
    out = check.run(tmp_path, summaries=stats)
    assert json.loads(json.dumps(out, allow_nan=False)) == out
    for menu in q.MENUS:
        fixed, flex = out[menu]["fixed"], out[menu]["flex"]
        assert fixed["contexts"] == 48 and flex["works"] == 24
        assert set(fixed["vs"]) == {"reuse6", "gp6"}
        assert set(flex["vs"]) == {"reuse6", "gp6", "patience6"}
        assert flex["winner"] == "budget1" and flex["family_pass"]
        assert flex["total_targets"] == 20*32768
        assert flex["vs"]["patience6"]["targets_ratio"] == .10
        assert flex["vs"]["reuse6"]["test_delta"] == pytest.approx(-.08)
    candidate = out["rate"]["fixed"]["winner"]
    stats["rate"][candidate]["vs"]["reuse6"]["family_test_upper"] += .01
    with pytest.raises(ValueError, match="Discrepant"):
        check.compare(out, stats)
    extra = tmp_path/"search"/"extra.json"
    extra.write_text("{}")
    with pytest.raises(ValueError, match="extra search"):
        check.run(tmp_path)
    extra.unlink()
    victim = next((tmp_path/"tests").rglob("*.json"))
    victim.write_bytes(victim.read_bytes() + b" ")
    with pytest.raises(ValueError, match="Changed receipt"):
        check.run(tmp_path)
    victim.unlink()
    with pytest.raises(ValueError, match="Missing or extra tests"):
        check.run(tmp_path)
    (tmp_path/"attempts").mkdir()
    (tmp_path/"attempts"/"failed.json").write_text("{}")
    with pytest.raises(ValueError, match="attempts"):
        check.run(tmp_path)


def test_work_level_pairing_and_correction():
    # Paired changes have zero mean and nonzero spread. The unadjusted
    # bound passes while the prespecified four-claim criterion fails.
    ref = {i: (1., 2. if i%2 else 6., 200) for i in range(24)}
    ours = {i: (1. + (-1)**i*.011, 1. if i%2 else 3., 100) for i in ref}
    r = check._compare(ours, ref)
    assert r["test_ci95"][1] < .005 < r["family_test_upper"]
    assert r["family_test_upper"] == pytest.approx(2.397875064657099*.011/math.sqrt(23))
    assert r["family_seconds_upper"] == r["family_targets_upper"] == 0.
    assert not r["family_pass"]
    assert r["wins"] == r["losses"] == 12
    # Ratio of sums differs from the average of the individual ratios.
    one = {i: (1., 1., 100) for i in ref}
    assert check._compare(one, ref)["seconds_ratio"] == .25


def test_reject_incomplete_or_invalid_bill(tmp_path):
    with pytest.raises(ValueError, match="Incomplete run"):
        check.run(tmp_path)
    r = dict(seen=[10]+[0]*11, calls=[[0, 5], [0, 10]])
    assert check._purchases(r) == r["seen"]
    with pytest.raises(ValueError, match="repeated purchase"):
        check._purchases(dict(r, calls=[[0, 10], [0, 10]]))
    with pytest.raises(ValueError, match="disagree"):
        check._purchases(dict(r, calls=[[0, 5]]))
    for malformed in ('{"loss":1,"loss":2}', '{"loss":NaN}', '{"loss":1e500}'):
        with pytest.raises(ValueError):
            check._load(malformed)

"""Synthetic telemetry tests. The GPU archives and held-out outcomes are unnecessary."""
from copy import deepcopy
import json

import numpy as np
import pytest

from scripts import portfolio_telemetry as tele
from tdmodel.horizon_metrics import read, sha
from tdmodel.trajectory_collect import write_json


def example(i, j):
    z = j % 4
    row = dict(run_id=i, steps=2560, lr=(.0041, .00167, .0064, .0026)[z], train_bytes=262144,
               parameters=346880, architecture="fixture", dataset="synthetic", seed=j//4, schedule="cosine")
    return dict(stage="prefix", gate=None, plan="abc", row=row, targets=512*512, updates=512,
                train=[5.6, 2.5, 2.3, 2., 1.9], validation=[5.6, 2.5, 2.3, 2.1, 2.+z*.01],
                telemetry=[dict(step=128*k, learning_rate=.002, gradient_norm=k+.2*j,
                                weight_norm=150.-k*z, train_loss=2.6-.1*k+.01*j) for k in range(1, 5)])


def synthetic(root, reports, letter, count):
    folder, report = root/letter, reports/letter
    (folder/"prefix").mkdir(parents=True)
    rows, panels, inputs, digests, truth = {}, {}, {}, {}, {}
    for j in range(count):
        i = letter+str(j)
        rec = example(i, j)
        rows[i] = rec["row"]
        panels.setdefault(letter+str(j//4), []).append(i)
        x = tele.extract(rec, rows[i], "abc")
        inputs[i] = dict(schedule="cosine", **{k: v for k, v in x.items() if k not in tele.FIELDS})
        truth[i] = dict(train=x["train"]+[1.5]*16, validation=x["validation"]+[2.-.001*j]*16)
    write_json(folder/"fit.json", {})
    write_json(folder/"plan.json", dict(panels=panels, rows=rows, fit=sha(folder/"fit.json")))
    write_json(folder/"issued.json", dict(inputs=inputs))
    for j, i in enumerate(rows):
        path = folder/"prefix"/(i+".json")
        write_json(path, dict(example(i, j), plan=sha(folder/"plan.json")))
        digests[i] = sha(path)
    gate = dict(plan=sha(folder/"plan.json"), prefix=digests, issued=sha(folder/"issued.json"))
    write_json(folder/"gate.json", gate)
    if letter in "AB":
        report.mkdir(parents=True)
        write_json(report/"gate.json", gate)
        write_json(report/"audit.json", dict(status="passed", runs=count, gate=sha(folder/"gate.json")))
        write_json(report/"trajectories.json", truth)
    return gate, truth


def test_prefix_restrictions():
    rec = example("A0", 0)
    good = tele.extract(rec, rec["row"], "abc")
    assert tele.extract(dict(rec, time=1., test=2.), rec["row"], "abc") == good
    for key in ("train", "validation", "telemetry"):
        changed = deepcopy(rec)
        changed[key].append(changed[key][-1])
        with pytest.raises(ValueError):
            tele.extract(changed, rec["row"], "abc")
    for bad in (dict(step=513), dict(gradient_norm=float("nan")), dict(test=1.)):
        changed = deepcopy(rec)
        changed["telemetry"][-1].update(bad)
        with pytest.raises(ValueError):
            tele.extract(changed, rec["row"], "abc")


def test_same_fit_different_channels_and_ranking():
    data = dict(inputs={}, panels={"a": list("abcd")})
    for j, i in enumerate("abcd"):
        r = example(i, j)
        data["inputs"][i] = tele.extract(r, r["row"], "abc")
    rows = tele.features(data)
    assert np.allclose(sum(v["relative"] for v in rows.values()), 0.)
    y = dict(a=1.5, b=1.4, c=1.6, d=1.3)
    models = tele.fit(rows, y)
    forecasts = tele.predict(models, data)
    assert len(forecasts) == 16
    changed = deepcopy(data)
    changed["inputs"]["a"]["gradient_norm"][-1] *= 100
    after = tele.predict(models, changed)
    for name, (blocks, _) in tele.ARMS.items():
        assert (forecasts[name] == after[name]) == ("grad" not in blocks)
    # Equal predictions break ties by rate. The two lowest rates are b then d.
    forecasts["all_8"] = dict.fromkeys(y, 1.4)
    score = tele.evaluate(dict(data=data, forecasts=forecasts), y)
    assert score["by_menu"]["all_8"]["a"]["order"] == list("bdac")
    assert score["metrics"]["all_8"]["regret_1"] == pytest.approx(.1)
    assert score["metrics"]["all_8"]["regret_2"] == 0.
    assert score["paired_vs_relative"]["relative_8"]["mae"]["tied"] == 1


def test_freeze_issue_then_score_without_heldout_read(tmp_path, monkeypatch):
    raw, early, report = tmp_path/"raw", tmp_path/"early", tmp_path/"report"
    out = report/"telemetry"
    for attr, value in (("RAW", raw), ("REPORT", report), ("OUT", out)):
        monkeypatch.setattr(tele, attr, value)
    for letter in "AB":
        synthetic(raw, report, letter, 128)
        monkeypatch.setitem(tele.TRAIN, letter, (sha(report/letter/"gate.json"), sha(report/letter/"trajectories.json")))
    monkeypatch.setitem(tele.COUNTS, "C", 4)
    tele.main(["freeze"])
    frozen = read(out/"frozen.json")
    assert set(frozen["train"]) == {"A", "B"}
    assert set(frozen["models"]) == tele.ARMS.keys()
    gate, truth = synthetic(early, report, "C", 4)
    tele.main(["issue", "--raw-root", str(early), "C"])
    assert not (report/"C").exists()
    (report/"C").mkdir()
    write_json(report/"C"/"gate.json", gate)
    write_json(report/"C"/"audit.json", dict(status="passed", runs=4, gate=sha(early/"C"/"gate.json")))
    write_json(report/"C"/"trajectories.json", truth)
    tele.main(["score", "C", "--raw-root", str(early)])
    assert read(out/"C-scores.json")["issued"] == sha(out/"C-issued.json")
    altered = read(out/"C-issued.json")
    altered["forecasts"]["all_8"]["C0"] += .01
    (out/"C-issued.json").write_text(json.dumps(altered))
    with pytest.raises(ValueError, match="replay drift"):
        tele.main(["score", "C", "--raw-root", str(early)])
    with (early/"C"/"prefix"/"C0.json").open("a") as file:
        file.write(" ")
    with pytest.raises(ValueError, match="Changed prefix"):
        tele.main(["issue", "C", "--raw-root", str(early)])
    with pytest.raises(ValueError, match="held-out"):
        tele.main(["issue", "A"])

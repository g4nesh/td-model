"""Unit conversions, issuance checks, and a tiny end-to-end synthetic portfolio."""
from copy import deepcopy

import numpy as np
import pytest

from scripts import portfolio_paths as paths
from tdmodel import portfolio_trajectory as pt
from tdmodel.horizon_metrics import read, sha
from tdmodel.trajectory_collect import write_json


@pytest.fixture(scope="module")
def model():
    return pt.fit()


def panel(series, model):
    rows, inputs, forecasts, truth = {}, {}, {}, {}
    for j, rate in enumerate((.00167, .0026, .0041, .0064)):
        i = series + "000" + "abcd"[j]
        recipe = dict(steps=2560, schedule="cosine", parameters=346880, train_bytes=262144, lr=rate)
        rows[i] = dict(recipe, architecture="synthetic", dataset="fixture")
        x = inputs[i] = dict(recipe, train=[5.6, 2.5, 2.3, 2., 1.9], validation=[5.6, 2.6, 2.4, 2.1, 2.])
        truth[i] = dict(train=x["train"]+[1.7]*16, validation=x["validation"]+[2.1 if not j else 1.7]*16,
                        test=9.)
        forecasts[i] = dict(reversal=dict(risk=.2 if j else .8))
        if series in ("C", "D"):
            forecasts[i]["paths"] = pt.predict(model, x)
    plan = dict(rows=rows, panels={series+"000": list(rows)},
                sources={"tdmodel/portfolio_trajectory.py": model["training"]["implementation_sha256"]})
    return plan, dict(inputs=inputs, forecasts=forecasts), truth


def write_fixture(folder, model):
    folder.mkdir()
    plan, issue, truth = panel(folder.name, model)
    write_json(folder/"fit.json", dict(trajectory=model) if folder.name in ("C", "D") else {})
    write_json(folder/"plan.json", dict(plan, fit=sha(folder/"fit.json")))
    write_json(folder/"issued.json", issue)
    write_json(folder/"gate.json", dict(plan=sha(folder/"plan.json"), issued=sha(folder/"issued.json")))
    write_json(folder/"audit.json", dict(runs=4, gate=sha(folder/"gate.json"), status="passed"))
    write_json(folder/"trajectories.json", truth)


def test_partial_and_full_immutable_reports(tmp_path, model, monkeypatch):
    monkeypatch.setattr(pt, "fit", lambda: model)
    for s in paths.SERIES:
        write_fixture(tmp_path/s, model)
    paths.run(tmp_path, ("A", "B"))
    assert not (tmp_path/"paths.json").exists()
    assert not (tmp_path/"C"/"paths.json").exists()
    assert read(tmp_path/"A"/"path-replay.json")["A000a"]["traj_last"] == [2.]*16
    paths.run(tmp_path)
    assert not (tmp_path/"C"/"path-replay.json").exists()
    r = read(tmp_path/"paths.json")
    assert r["runs"] == 16 and r["points"] == 256
    assert r["reversal"]["events"] == 4 and r["reversal"]["brier"] == pytest.approx(.04)
    assert r["subsets"]["regime=prospective"]["runs"] == r["subsets"]["regime=retrospective"]["runs"] == 8
    assert r["metrics"]["traj_last"]["path_mae"] == pytest.approx(.25)
    assert len(r["bands"]["coverage_by_horizon"]) == 16
    assert r["series_sha256"] == {s: sha(tmp_path/s/"paths.json") for s in paths.SERIES}
    with (tmp_path/"D"/"issued.json").open("a") as file:
        file.write(" ")
    with pytest.raises(ValueError, match="gate drift"):
        paths.run(tmp_path, ("D",))
    (tmp_path/"A"/"path-replay.json").write_text("{}")
    with pytest.raises(ValueError, match="Preserve"):
        paths.run(tmp_path, ("A",))


def test_replay_checks_all_methods_and_scores_original(model):
    plan, issue, _ = panel("C", model)
    original = issue["forecasts"]["C000a"]["paths"]
    original["traj_last"][2] += 1e-11
    assert paths._forecast("C", model, plan, issue)["C000a"] == original
    original["traj_last"][2] += .001
    with pytest.raises(ValueError, match="replay mismatch"):
        paths._forecast("C", model, plan, issue)
    with pytest.raises(ValueError, match="Unexpected historical"):
        paths._forecast("B", model, plan, issue)
    del issue["forecasts"]["C000a"]["paths"]
    with pytest.raises(ValueError, match="Invalid 16-point"):
        paths._forecast("C", model, plan, issue)


def test_prefix_locked_and_test_values_ignored(model):
    plan, issue, truth = panel("A", model)
    forecasts = paths._forecast("A", model, plan, issue)
    first = paths._records("A", plan, issue, forecasts, truth)
    changed = deepcopy(truth)
    del changed["A000a"]["test"]
    second = paths._records("A", plan, issue, forecasts, changed)
    assert paths.summarize(first, model) == paths.summarize(second, model)
    changed["A000a"]["train"][4] += .1
    with pytest.raises(ValueError, match="changed prefix"):
        paths._records("A", plan, issue, forecasts, changed)
    truth["A000a"]["validation"].pop()
    with pytest.raises(ValueError, match="Invalid or changed"):
        paths._records("A", plan, issue, forecasts, truth)
    issue["inputs"]["A000a"]["train"].append(.9)
    with pytest.raises(ValueError, match="five"):
        paths._forecast("A", model, plan, issue)
    del issue["inputs"]["A000a"]
    with pytest.raises(ValueError, match="Incomplete panel"):
        paths._forecast("A", model, plan, issue)


def test_ppl_asymmetry_and_simultaneous_coverage():
    e = np.zeros((len(pt.METHODS), 16))
    e[pt.METHODS.index(pt.PRIMARY), [0, 1, -1]] = (.048, -.051, .05)
    records = [dict(errors=e, risk=.8, event=True), dict(errors=e*0, risk=.2, event=False)]
    report = paths._summarize(records, [.049]*16)
    item = report["metrics"][pt.PRIMARY]
    assert item["path_mae"] == pytest.approx((.048+.051+.05)/32)
    assert item["terminal_mae"] == item["terminal_bias"] == .025
    assert item["points_within_5pct_ppl"] == 31
    assert item["path_within_5pct_ppl"] == item["terminal_within_5pct_ppl"] == 1
    assert report["bands"]["point_coverage"] == 30/32
    assert report["bands"]["simultaneous_coverage"] == report["bands"]["terminal_coverage"] == .5
    assert report["reversal"]["tp"] == 1 and report["reversal"]["fp"] == report["reversal"]["fn"] == 0
    records[0]["risk"] = None
    assert paths._summarize(records, [.049]*16)["reversal"]["brier"] is None

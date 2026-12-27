"""Build a local two-series explorer with matched synthetic four-rate menus."""
import json

import pytest

from scripts import portfolio_analysis as analysis, portfolio_explorer as explorer
from tdmodel import portfolio_trajectory as pt
from tdmodel.horizon_metrics import read, sha
from tdmodel.trajectory_collect import write_json


@pytest.fixture(scope="module")
def model():
    return pt.fit()


def make_menu(folder, model):
    folder.mkdir()
    menu = folder.name+"000"
    ids = [menu+c for c in "abcd"]
    rows, inputs, forecasts, curves = {}, {}, {}, {}
    for j, i in enumerate(ids):
        row = dict(steps=2560, lr=(.0041, .00167, .0064, .0026)[j], train_bytes=262144,
                   schedule="cosine", parameters=346880)
        rows[i] = dict(row, dataset="test</script>", architecture="fixture", seed=123)
        x = inputs[i] = dict(row, train=[5., 2.5, 2.3, 2.2, 1.8], validation=[5., 2.5, 2.4, 2.3, 2.+.01*j])
        curves[i] = dict(train=x["train"]+[1.6]*16, validation=x["validation"]+[1.9-.02*j]*16, test=2.+j*.03)
        forecasts[i] = dict(paths=pt.predict(model, x)) if folder.name == "E" else {}
    plan = dict(panels={menu: ids}, rows=rows)
    write_json(folder/"plan.json", plan)
    write_json(folder/"issued.json", dict(inputs=inputs, forecasts=forecasts))
    gate = dict(plan=sha(folder/"plan.json"), issued=sha(folder/"issued.json"),
                rankings={m: {menu: ids} for m in ("reversal_split", "early", "three_case", "rp_recipe")})
    write_json(folder/"gate.json", gate)
    write_json(folder/"audit.json", dict(status="passed", runs=4, gate=sha(folder/"gate.json"),
                                        screen_wall_s=12., training_wall_s=20.))
    write_json(folder/"trajectories.json", curves)
    result = analysis.trials(plan, gate, curves)[menu]
    write_json(folder/"scores.json", dict(n=1, metrics=result["budgets"]))
    return result


def test_replay_choices_budgets_and_provenance(tmp_path, model, monkeypatch):
    monkeypatch.setattr(pt, "fit", lambda: model)
    make_menu(tmp_path/"A", model)
    make_menu(tmp_path/"E", model)
    (tmp_path/"C").mkdir()
    explorer.main([str(tmp_path)])
    page = (tmp_path/"explorer.html").read_text()
    payload = page.split('id="data">', 1)[1].split("</script>", 1)[0]
    assert '"train":' not in payload and '"train_bytes":' not in payload and "<" not in payload
    assert "https://" not in page
    data = json.loads(payload)
    assert list(data["series"]) == ["A", "E"]
    for name, s in data["series"].items():
        assert s["replay"] == (name == "A")
        m = s["menus"][0]
        assert m["runs"][m["winner"]]["id"] == name+"000d"
        assert all(len(r["actual"]) == 21 and len(r["forecast"]) == len(pt.METHODS)
                   and all(len(v) == 16 for v in r["forecast"]) for r in m["runs"])
        for k, metrics in s["metrics"].items():
            choices = dict(zip(metrics, m["choices"][k], strict=True))
            assert metrics["direct_rp_recipe"]["fraction"] == int(k)/4
            assert metrics["rp_recipe"]["fraction"] == (1+int(k))/5
            assert choices["rp_recipe"] == choices["direct_rp_recipe"] == [2, 0][:int(k)]
            assert choices["uniform"] is None
            assert metrics["reversal_split"]["regret"] == pytest.approx(.06 if k == "1" else .04)
            assert metrics["reversal_split"]["test_difference"] == pytest.approx(-.09 if k == "1" else -.06)
            assert choices["validation_20"] == [2, 0][:int(k)]
            race = "race_10_40" if k == "1" else "race_10_30"
            assert metrics[race]["fraction"] == metrics["rp_recipe"]["fraction"]


def test_binding_and_score_drift(tmp_path, model):
    folder = tmp_path/"A"
    make_menu(folder, model)
    scores = read(folder/"scores.json")
    scores["metrics"]["2"]["early"]["regret"] += .001
    (folder/"scores.json").write_text(json.dumps(scores))
    with pytest.raises(ValueError, match="Metric mismatch"):
        explorer.series_data(folder, model)
    with (folder/"issued.json").open("a") as stream:
        stream.write(" ")
    with pytest.raises(ValueError, match="binding"):
        explorer.series_data(folder, model)

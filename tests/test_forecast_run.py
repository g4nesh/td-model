import json
from pathlib import Path

import numpy as np
import pytest

from tdmodel.forecast_run import predict

REPORT = Path(__file__).resolve().parents[1] / "reports" / "horizon-pilot-2026-12-26"


def load(name):
    return json.loads((REPORT/f"{name}.json").read_text())


def test_issued_example_replays_without_training_or_other_runs():
    model = load("predictor")
    row = load("example-prefix")
    saved = load("example-forecast")["trajectories"]
    issued = predict(model, row)
    assert len(saved) == 22 and set(issued["trajectories"]) == set(saved)
    for name, values in issued["trajectories"].items():
        np.testing.assert_allclose(values, saved[name],rtol=0,atol=1e-9)
    assert issued["query_steps"] == list(range(80,801,40))
    assert "target_calibration" not in model["fitted"]["laws"]
    assert "training_run_ids" not in model["fitted"]["laws600"]


@pytest.mark.parametrize("change", [dict(future=[]), dict(endpoint=1.), dict(wd=-.1),
                                     dict(lr=.003), dict(prefix=[1,2,3]), dict(state={"wrong":3})])
def test_reject_unbound_or_future_inputs(change):
    with pytest.raises(ValueError):
        predict(load("predictor"),{**load("example-prefix"),**change})

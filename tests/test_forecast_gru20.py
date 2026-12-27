import math
import pytest
from scripts.forecast_gru20 import forecast

PREFIX = [5.53, 3.21, 3.13, 3.08, 3.03]


def test_frozen_gru20():
    result = forecast(.001, "flat", PREFIX)
    assert result["method"] == "frozen_20" and abs(result["shift_steps"]) <= 160
    rows = result["forecast"]
    assert [r["step"] for r in rows] == list(range(200,801,40))
    assert all(r["perplexity"] == math.exp(r["nll"]) for r in rows)
    assert forecast(.001, "cosine", PREFIX)["forecast"] != rows


@pytest.mark.parametrize("lr,schedule,losses", [
    (.003,"flat",PREFIX), (.0001,"flat",PREFIX), (.001,"linear",PREFIX),
    (.001,"cosine",PREFIX[:-1]), (.001,"flat",PREFIX+[2.9]), (.001,"flat",PREFIX[:4]+[float("nan")]),
])
def test_reject_unsupported_requests(lr,schedule,losses):
    with pytest.raises(ValueError):
        forecast(lr, schedule, losses)

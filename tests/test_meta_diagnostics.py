import numpy as np
import pytest

from scripts.meta_diagnostics import PAIRS, decomposition, sensitivity, swap


def test_exact_decomposition():
    e = np.broadcast_to(np.array([0., 1., 2., 5.])[None,None,:,None], (12,2,4,16))
    d = decomposition(e)
    assert d["mse"] == 7.5
    assert d["recipe_mean_error_mse"] == 4.
    assert d["within_recipe_seed_error_mse"] == 3.5
    assert d["early_mae"] == d["middle_mae"] == d["late_mae"] == 2.


def test_leave_a_rate_out():
    s = sensitivity([1.,2.,-6.])
    assert s["mean_gain"] == -1 and s["rate_wins"] == 2
    assert s["omit_each_rate"] == [-2.,-2.5,1.5]


def test_swap_preserves_visible_losses_and_allows_only_other_seeds():
    group = {(1., "flat"):list(range(4))}
    inputs = {i:dict(lr=1., schedule="flat", loss=i, state=i) for i in range(4)}

    def predict(_, x):
        return {**{name:x["loss"] for name in PAIRS.values()},
                **{name:(x["loss"],x["state"]) for name in PAIRS}}

    records = list(swap(None, inputs, group, predict))
    assert len(records) == 12 and len({(r["run_id"], r["donor"]) for r in records}) == 12
    for r in records:
        assert r["run_id"] != r["donor"]
        assert set(r["forecasts"].values()) == {(r["run_id"], r["donor"])}
    inputs[1]["lr"] = 2.
    with pytest.raises(ValueError, match="donor"):
        list(swap(None, inputs, group, predict))


def test_swap_rejects_loss_only_leak():
    inputs = {i:dict(lr=1., schedule="flat", state=i) for i in range(4)}
    with pytest.raises(ValueError, match="Loss-only"):
        list(swap(None, inputs, {(1.,"flat"):list(inputs)},
                  lambda _,x:{name:x["state"] for name in PAIRS.values()}))

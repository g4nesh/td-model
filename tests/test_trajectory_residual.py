import pytest
import numpy as np

from tdmodel.trajectory_residual import reference

KEYS = {"loss": ["loss_std"], "update": ["grad_norm"]}


def row(i, **changes):
    out = dict(recipe=f"r{i}", steps=200, lr=.001, schedule="flat", prefix=[float(i)]*4,
               state={"loss_std": float(i), "grad_norm": float(i)}, future=[float(i)]*19, run_id=str(i))
    return {**out, **changes}


def test_training_references_exclude_own_recipe_and_other_training_conditions():
    target = row(2)
    target.pop("future")
    train = [row(2, future=None), row(2, run_id="sibling", future=None),
             row(3, lr=.002), row(4, steps=400), row(5, schedule="cosine"), row(6), row(8)]
    ids, x, y = reference(target, train, KEYS)
    assert ids == ["6", "8"]
    assert x["blocks"] == {"prefix": [-5]*4, "loss": [-5], "update": [-5]}
    np.testing.assert_equal(y, [7]*19)
    assert reference(row(2, future=object()), train, KEYS)[:2] == (ids, x)
    with pytest.raises(ValueError, match="No support"):
        reference(target, train[:-2], KEYS)

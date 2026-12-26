from types import SimpleNamespace

import numpy as np
import pytest

from scripts.marin_transfer_checks import donors, evaluate_draws, inner_split


def test_whole_groups_removed_before_scale_validation():
    def case(size, group):
        return SimpleNamespace(partition="train", config_features={"model.parameter_count":size}, group_id=group)
    rows = [case(1, "A"),case(2,"B"),case(2,"C"),case(3,"C")]
    train,val = inner_split(rows)
    assert train == rows[:2] and val == rows[-1:]
    rows[0].partition = "test"
    with pytest.raises(ValueError):
        inner_split(rows)


def test_draws_share_calibration_and_exclude_target_group():
    groups = np.array(["a","a","b","c","d","d"])
    ids = donors(groups,32,3,42)
    assert ids.shape == (32,6,3)
    assert (ids == donors(groups,32,3,42)).all()
    assert (ids[:,0] == ids[:,1]).all() and (ids[:,4]==ids[:,5]).all()
    assert (groups[ids] != groups[None,:,None]).all()
    for draw in ids:
        for target, ix in enumerate(draw):
            assert set(groups[ix]) == set(groups)-{groups[target]}
    with pytest.raises(ValueError):
        donors(groups,3,4,123)


def test_balanced_errors_and_literal_perplexity():
    truth = np.ones((3,5))
    pred = truth.copy()
    pred[0:2,-1] += .049
    result = evaluate_draws(pred[None,:,:],truth,["A","A","B"])
    assert result["endpoint_mae"] == pytest.approx(.0245)
    assert result["endpoint_within_5pct_group_rate"] == .5
    assert result["all_five_within_5pct_run_rate"] == pytest.approx(1/3)


def test_fixed_panel_is_order_invariant_and_disjoint():
    from scripts.marin_fixed_anchors import choose, fit_offsets
    g = np.array(list("aabbcccdef"))
    ids = np.array([f"run{i}" for i in range(len(g))])
    chosen, held = choose(g,ids)
    assert len(set(g[chosen]))==3
    assert not set(g[chosen]).intersection(g[held])
    assert (ids[chosen] == ids[::-1][choose(g[::-1],ids[::-1])[0]]).all()
    assert np.allclose(fit_offsets(np.ones((3,5)),np.zeros((3,5))),-1.)
    with pytest.raises(ValueError):
        fit_offsets(np.ones((3,5)),np.zeros((2,5)))

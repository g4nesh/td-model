import pytest

from scripts import portfolio_reuse as study
from scripts.portfolio_anchors import direct


def paired():
    plan = dict(rows={}, panels={})
    curves = {}
    ranks = {k: {} for k in (*study.COMMON, "rp_local_recipe")}
    for seed in (0, 1):
        p = f"A00{seed}"
        ids = plan["panels"][p] = [p + name for name in "abcd"]
        for i, lr in zip(ids, (1, 4, 2, 3) if not seed else (4, 3, 1, 2)):
            plan["rows"][i] = dict(run_id=i, lr=lr, seed=seed, dataset="book", steps=100)
            # Only expose first-seed validation and second-seed test losses.
            curves[i] = dict(test=lr * .05) if seed else dict(validation=[-lr])
        if not seed:
            for k in ranks:
                ranks[k][p] = [ids[j] for j in (0, 2, 3, 1)]
    return plan, dict(rankings=ranks), curves


def test_new_seed_maps_rates_not_names_and_cannot_choose_by_second_seed():
    plan, gate, curves = paired()
    results = study.replay(plan, gate, curves)["A000"]["policies"]
    assert results["exhaustive"]["test"] == .2
    assert results["high_rp_local"] == dict(lr=4, fraction=.68, difference=0, test=.2,
                                               regret=.2-.05, same=1, large=0)
    assert results["rp_local"]["difference"] == -.1
    assert results["recipe"]["fraction"] == .6
    assert results["fixed_2"]["fraction"] == .2
    assert results["rp_local"]["lr"] == 2
    assert "traj_progress" not in results
    curves["A001d"]["test"] = 100.
    assert study.replay(plan, gate, curves)["A000"]["policies"]["rp_local"]["lr"] == 2


def test_rejects_mismatched_or_incomplete_seeds():
    for key, value in (("steps", 300), ("lr", 5), ("seed", 0)):
        plan, gate, curves = paired()
        plan["rows"]["A001a"][key] = value
        with pytest.raises(ValueError):
            study.replay(plan, gate, curves)


def test_static_anchor_avoids_duplicate_and_handles_ties():
    rates = [1, 2, 3, 4]
    results = direct(rates, [4, 3, 2, 1], dict.fromkeys(rates, 1))
    assert len(results) == 8
    assert results["high_recipe"] == 3
    assert results["low_recipe"] == results["pair_14"] == 1
    with pytest.raises(ValueError):
        direct(rates, [4, 4, 2, 1], dict.fromkeys(rates, 1))

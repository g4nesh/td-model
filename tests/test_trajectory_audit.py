import pytest

from scripts.trajectory_plan import panel
from tdmodel.trajectory_audit import partitions, assert_split, verify_swap


@pytest.mark.parametrize("mode", [None, "schedule", "steps"])
def test_reconstruct_splits_and_reject_wrong_donors(mode):
    data = {r["run_id"]: r for r in panel()}
    splits = list(partitions(data.values(), mode))
    for fold, (train, test) in enumerate(splits):
        assert len(train) == (144 if mode is None else 72)
        assert len(test) == (48 if mode is None else 24)
        for key in ("seed", "recipe"):
            assert {data[k][key] for k in train}.isdisjoint(data[k][key] for k in test)
        if mode:
            assert {data[k][mode] for k in train}.isdisjoint(data[k][mode] for k in test)
        row = dict(fold=fold, train_run_ids=sorted(train), test_run_ids=sorted(test))
        assert_split(row, splits)
        row["test_run_ids"][0] = row["train_run_ids"][0]
        with pytest.raises(ValueError, match="Wrong"):
            assert_split(row, splits)


def test_swaps_must_match_schedule_and_horizon_but_change_seed():
    data = {r["run_id"]: r for r in panel()}
    row = {"run_id": "r00-200-0-flat", "state_donor_run_id": "r00-200-1-flat"}
    verify_swap(row, data)
    for donor in ("r00-200-0-flat", "r00-400-1-flat", "r00-200-1-cosine", "r01-200-1-flat"):
        with pytest.raises(ValueError, match="donor"):
            verify_swap({**row, "state_donor_run_id": donor}, data)

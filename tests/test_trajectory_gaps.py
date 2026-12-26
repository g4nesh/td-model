from copy import deepcopy
import itertools
import json

import numpy as np
import pytest

from tdmodel import trajectory_gaps as tg


def rows():
    result = []
    for recipe, steps, schedule, rep in itertools.product(range(4), (200, 400), ("flat", "cosine"), range(2)):
        seed = steps + rep
        value = rep * (.1 + recipe * .01)
        result.append(dict(run_id=f"r{recipe}-{steps}-{schedule}-{rep}", recipe=f"r{recipe}",
                           lr=.001*(recipe+1), wd=.1, steps=steps, schedule=schedule, seed=seed,
                           prefix=[3+value]*4, future=[2+value]*19,
                           state={"loss_mean": 3+value, "loss_std": value/2,
                                  "grad_norm": value/3, "adam_m_norm": value/4}))
    return result


def paired():
    data = rows()
    return tg.pair_data(data, sorted(data[0]["state"]))


def test_seed_orientation_blocks_and_loss_mean_exclusion():
    contexts, truth, schema = paired()
    assert len(contexts) == 16 and truth.shape == (16, 19)
    assert "loss_mean" not in schema["loss"]
    assert all(c["higher_seed"] > c["lower_seed"] for c in contexts)
    assert np.all(truth > 0)
    np.testing.assert_allclose(contexts[0]["blocks"]["prefix"], [.1]*4)
    np.testing.assert_allclose(contexts[0]["blocks"]["loss"], [.05])


def test_visible_differences_ignore_future_changes():
    data = rows()
    before, y1, _ = tg.pair_data(data, sorted(data[0]["state"]))
    changed = deepcopy(data)
    changed[0]["future"] = [987.]*19
    after, y2, _ = tg.pair_data(changed, sorted(data[0]["state"]))
    assert before == after
    assert not np.array_equal(y1, y2)


def test_train_rms_block_width_scaling_and_no_test_refit():
    contexts, _, _ = paired()
    x, fitted = tg.transform(contexts[:8], "full")
    assert x.shape == (8, 7)
    for block in (slice(0, 4), slice(4, 5), slice(5, 7)):
        assert np.mean(np.sum(x[:, block]**2, axis=1)) == pytest.approx(1.)
    changed = deepcopy(contexts[8:])
    for c in changed:
        for block in c["blocks"]:
            c["blocks"][block] = [-100*v for v in c["blocks"][block]]
    z1, _ = tg.transform(contexts[8:], "full", fitted)
    z2, saved = tg.transform(changed, "full", fitted)
    np.testing.assert_allclose(z2, -100*z1)
    assert saved == fitted


def test_zero_features_have_finite_transform():
    contexts, _, _ = paired()
    for c in contexts:
        c["blocks"]["prefix"] = [0.]*4
    x, transform = tg.transform(contexts, "prefix")
    assert not x.any() and transform["prefix"]["rms"] == [1.]*4


def test_metrics_zero_baseline_recipe_wins_and_sign():
    contexts, truth, _ = paired()
    pred = {"zero": np.zeros_like(truth), **{name: truth.copy() for name in tg.METHOD_BLOCKS}}
    report = tg.summarize(contexts, truth, pred)
    assert report["methods"]["full"]["endpoint_mae"] == 0
    assert report["methods"]["zero"]["endpoint_mae"] == pytest.approx(.115)
    assert report["methods"]["full"]["endpoint_sign"]["accuracy_nonzero_truth"] == 1
    assert report["comparisons"]["full_vs_zero"]["endpoint"]["recipe_wins"] == 4
    assert report["comparisons"]["full_vs_prefix"]["endpoint"]["recipe_ties"] == 4


@pytest.mark.skipif(tg.torch is None, reason="PyTorch training extra unavailable")
def test_float64_ridge_matches_reference_and_is_antisymmetric():
    contexts, y, _ = paired()
    fitted = tg.fit(contexts[:12], y[:12], "full", "cpu")
    x, _ = tg.transform(contexts[:12], "full", fitted["transforms"])
    weights = np.linalg.solve(x.T@x + 1.2*np.eye(x.shape[1]), x.T@y[:12])
    np.testing.assert_allclose(fitted["weights"], weights, atol=1e-12, rtol=1e-12)
    held = deepcopy(contexts[12:])
    normal = tg.predict(fitted, held, "cpu")
    for c in held:
        c["blocks"] = {name: [-v for v in values] for name, values in c["blocks"].items()}
    np.testing.assert_allclose(tg.predict(fitted, held, "cpu"), -normal, atol=1e-12, rtol=1e-12)
    assert fitted["intercept"] is None


@pytest.mark.skipif(tg.torch is None, reason="PyTorch training extra unavailable")
def test_complete_crossfit_artifacts(tmp_path):
    data = rows()
    inp = tmp_path / "inputs"
    inp.mkdir()
    for r in data:
        (inp / (r["run_id"] + ".json")).write_text(json.dumps(r))
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps([{k:r[k] for k in tg.PLAN_FIELDS} for r in data]))
    output = tmp_path / "output"
    report = tg.run(plan, inp, output, "cpu")
    assert report["fits"] == 16
    preds = [json.loads(line) for line in (output / "predictions.jsonl").read_text().splitlines()]
    assert len(preds) == 16*5
    assert len({(r["pair_id"], r["method"]) for r in preds}) == len(preds)
    for attempt in report["attempts"]:
        train = {p.split('/')[0] for p in attempt["train_pair_ids"]}
        held = {p.split('/')[0] for p in attempt["held_pair_ids"]}
        assert train.isdisjoint(held)
    with pytest.raises(FileExistsError): tg.run(plan, inp, output, "cpu")

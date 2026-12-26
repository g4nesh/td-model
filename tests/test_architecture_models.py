import copy
import math

import pytest

from tdmodel import architecture_models as am
from tdmodel.branching import DEFAULT, _assert_equal, _data, _merge
from tdmodel.horizon_collect import ScheduledEngine


def config(architecture="gru"):
    return _merge(DEFAULT, {"metadata": {"architecture": architecture, "schedule": "cosine"},
                            "model": {"width": 8, "layers": 2, "context_length": 8},
                            "data": {"length": 256},
                            "training": {"steps": 8, "batch_size": 2, "eval_every": 2, "eval_batches": 1}})


@pytest.mark.parametrize("architecture", [None, "lstm", ""])
def test_rejects_unknown_architecture_before_torch(architecture):
    cfg = config(architecture)
    with pytest.raises(ValueError, match="architecture"):
        am.count(cfg)


def test_count_matches_formula_and_preserves_rng_without_cuda():
    torch = pytest.importorskip("torch")
    cfg = config()
    cfg["device"] = "cuda:999"
    before = torch.get_rng_state().clone()
    assert am.count(cfg) == 512*8 + 2*(6*8*8 + 6*8)
    assert torch.equal(before, torch.get_rng_state())


def test_transformer_is_exact_original_engine_and_weights():
    pytest.importorskip("torch")
    cfg = config("transformer")
    data, _ = _data(cfg)
    baseline = ScheduledEngine(cfg, data)
    expected = baseline.snapshot()
    actual = am.engine(cfg, data)
    assert type(actual) is ScheduledEngine
    _assert_equal(expected, actual.snapshot())
    assert am.count(cfg) == sum(p.numel() for p in actual.model.parameters())


def test_gru_fused_causal_and_dropout_before_head():
    torch = pytest.importorskip("torch")
    cfg = config()
    data, _ = _data(cfg)
    model = am.engine(cfg, data).model.eval()
    assert isinstance(model.recurrent, torch.nn.GRU)
    assert isinstance(model.dropout, torch.nn.Dropout)
    first = torch.tensor([[1, 2, 3, 4]])
    second = torch.tensor([[1, 2, 8, 9]])
    assert model(first).shape == (1, 4, 256)
    torch.testing.assert_close(model(first)[:, :2], model(second)[:, :2], rtol=0, atol=0)


@pytest.mark.parametrize("architecture", ["gru", "transformer"])
def test_checkpoint_resume_and_sibling_isolation(architecture):
    pytest.importorskip("torch")
    result = am.verify_restoration(config(architecture))
    assert result["unchanged_resume_equal"] and result["sibling_order_independent"]
    assert result["checkpoint_unmodified"]


def test_gru_state_features_are_finite_and_do_not_mutate_core_state():
    pytest.importorskip("torch")
    from tdmodel.trajectory_collect import state_features, _core_state
    cfg = config()
    data, _ = _data(cfg)
    trainer = am.engine(cfg, data)
    trainer.train_to(2)
    before = copy.deepcopy(_core_state(trainer.snapshot()))
    values = state_features(trainer)
    _assert_equal(before, _core_state(trainer.snapshot()))
    assert all(math.isfinite(value) for value in values.values())
    assert "loss_mean" in values and any("recurrent" in key for key in values)


def test_cuda_gru_restoration_when_available():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA preflight requires the actual GPU")
    cfg = config()
    cfg["device"] = "cuda"
    assert am.verify_restoration(cfg)["sibling_order_independent"]

from copy import deepcopy
import random
from types import SimpleNamespace

import numpy as np
import pytest

from tdmodel.transition_state import ADAM_FEATURES, GRAD_FEATURES, measure


class Tensor:
    def __init__(self, values):
        self.values = np.array(values, dtype=float)
        self.requires_grad = True
        self.grad = None

    def detach(self): return self
    def cpu(self): return self
    def numpy(self): return self.values


def fixture(zero=False):
    p = Tensor([2., 4.]); p.grad = Tensor([0., 0.] if zero else [3., 4.])
    m = Tensor([0., 0.] if zero else [.3, .4])
    v = Tensor([0., 0.] if zero else [.09, .16])
    optimizer = SimpleNamespace(param_groups=[dict(params=[p], betas=(.9, .99), eps=1e-8)],
                                state={p: dict(step=1., exp_avg=m, exp_avg_sq=v)})
    return SimpleNamespace(step=1, telemetry=[{"gradient_norm": 5.}], optimizer=optimizer,
                           model=SimpleNamespace(named_parameters=lambda: [("recurrent.weight_ih_l0", p)])), p


def test_known_gradients_bias_correction_and_feature_contract():
    obj, p = fixture()
    got = measure(obj)
    assert set(got) == set(GRAD_FEATURES+ADAM_FEATURES)
    assert all(type(v) is float and np.isfinite(v) for v in got.values())
    assert got["grad_rms"] == pytest.approx(5/np.sqrt(2))
    assert got["grad_recurrent_energy_fraction"] == pytest.approx(1.)
    assert got["grad_abs_mean"] == 3.5
    assert got["grad_to_parameter_norm"] == pytest.approx(5/np.sqrt(20))
    assert got["adam_update_rms"] == pytest.approx(1., abs=1e-8)
    assert got["adam_m_grad_cosine"] == pytest.approx(1.)


def test_read_only_and_rng_unchanged():
    obj, p = fixture()
    before = [p.values.copy(), p.grad.values.copy(), obj.optimizer.state[p]["exp_avg"].values.copy(),
              obj.optimizer.state[p]["exp_avg_sq"].values.copy()]
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    assert measure(obj) == measure(obj)
    assert random.getstate() == python_rng
    assert np.array_equal(np.random.get_state()[1], numpy_rng[1])
    after = [p.values, p.grad.values, obj.optimizer.state[p]["exp_avg"].values, obj.optimizer.state[p]["exp_avg_sq"].values]
    for old, new in zip(before, after): np.testing.assert_array_equal(old, new)


def test_zero_gradients_and_moments_are_finite():
    obj, _ = fixture(zero=True)
    result = measure(obj)
    assert all(np.isfinite(v) for v in result.values())
    assert result["adam_update_grad_cosine"] == result["grad_rms"] == 0.


@pytest.mark.parametrize("problem", ["missing_gradient", "missing_moment", "stale", "nan", "negative_v", "untrained"])
def test_rejects_unavailable_or_invalid_state(problem):
    obj, p = fixture()
    if problem == "missing_gradient": p.grad = None
    if problem == "missing_moment": del obj.optimizer.state[p]["exp_avg"]
    if problem == "stale": obj.optimizer.state[p]["step"] = 2.
    if problem == "nan": p.grad.values[0] = np.nan
    if problem == "negative_v": obj.optimizer.state[p]["exp_avg_sq"].values[0] = -1.
    if problem == "untrained": obj.step = 0
    with pytest.raises(ValueError): measure(obj)


def test_real_gru_training_state_and_torch_rng_are_unchanged():
    torch = pytest.importorskip("torch")
    from tdmodel.architecture_models import engine
    from tdmodel.branching import DEFAULT, _merge, _data, _assert_equal
    cfg = _merge(DEFAULT, {"metadata": {"architecture": "gru", "schedule": "cosine"},
                           "model": {"width": 8, "layers": 1, "context_length": 8},
                           "data": {"length": 256},
                           "training": {"steps": 8, "batch_size": 2, "eval_every": 2, "eval_batches": 1}})
    data, _ = _data(cfg)
    obj = engine(cfg, data); obj.train_to(2)
    before = deepcopy(obj.snapshot()); gradients = [p.grad.clone() for p in obj.model.parameters()]
    result = measure(obj)
    _assert_equal(before, obj.snapshot())
    for prior, parameter in zip(gradients, obj.model.parameters()):
        torch.testing.assert_close(prior, parameter.grad, rtol=0, atol=0)
    assert all(np.isfinite(value) for value in result.values())

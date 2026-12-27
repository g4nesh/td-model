import copy

import numpy as np
import pytest

from tdmodel import architecture_models, hybrid_engine as hybrid
from tdmodel.branching import _assert_equal, _data
from tdmodel.transition_state import measure as original_measure, GRAD_FEATURES, ADAM_FEATURES


def row(architecture):
    return dict(architecture=architecture, cell=architecture, steps=1600, lr=.001, wd=.075,
                seed=150000, schedule="cosine", run_id="fixture-"+architecture)


def tiny(architecture, device="cpu"):
    cfg = hybrid.config(row(architecture))
    cfg.update(device=device, threads=1)
    cfg["model"].update(width=8, layers=2, context_length=8)
    cfg["training"].update(steps=12, warmup_steps=1, batch_size=2, eval_every=12, eval_batches=1)
    cfg["data"] = dict(kind="synthetic", name="synthetic-byte-fixture", length=256)
    return cfg


@pytest.mark.parametrize("architecture", hybrid.SPECS)
def test_config_matched_counts_and_original_recipe(architecture):
    cfg = hybrid.config(row(architecture)); spec = hybrid.SPECS[architecture]
    assert cfg["model"] == dict(width=spec["width"], layers=4, heads=4, context_length=64, dropout=.1)
    assert cfg["training"]["warmup_steps"] == 80 and cfg["training"]["steps"] == 1600
    assert cfg["metadata"] == dict(architecture=architecture, schedule="cosine")
    assert abs(spec["parameters"]/1894320-1) < .002


@pytest.mark.parametrize("changed", [dict(architecture="transformer"), dict(cell="gru_large"),
                                      dict(lr=True), dict(steps=False), dict(seed=-1), dict(schedule="linear")])
def test_invalid_config_rejected_without_torch(changed):
    with pytest.raises(ValueError): hybrid.config({**row("gru"), **changed})


@pytest.mark.parametrize("architecture", hybrid.SPECS)
def test_exact_parameter_counts_cpu_rng_and_no_cuda_allocation(architecture):
    torch = pytest.importorskip("torch")
    cfg = hybrid.config(row(architecture)); cfg["device"] = "cuda:999"
    before = torch.get_rng_state().clone()
    assert hybrid.count(cfg) == hybrid.SPECS[architecture]["parameters"]
    assert torch.equal(before, torch.get_rng_state())


def test_gru_is_exact_original_engine_and_state_semantics():
    pytest.importorskip("torch")
    cfg = tiny("gru"); data, _ = _data(cfg)
    first = architecture_models.engine(cfg, data); first.train_to(2)
    expected = first.snapshot(); expected_features = original_measure(first)
    second = hybrid.engine(cfg, data); second.train_to(2)
    assert type(second) is architecture_models.GRUEngine
    _assert_equal(expected, second.snapshot())
    assert hybrid.measure(second) == expected_features


@pytest.mark.parametrize("architecture", hybrid.SPECS)
def test_causal_logits_and_natural_core(architecture):
    torch = pytest.importorskip("torch")
    cfg = tiny(architecture); data, _ = _data(cfg)
    obj = hybrid.engine(cfg, data); model = obj.model.eval()
    first = torch.tensor([[1, 2, 3, 4, 5, 6]])
    changed = torch.tensor([[1, 2, 3, 9, 10, 11]])
    actual, other = model(first), model(changed)
    assert actual.shape == (1, 6, 256)
    torch.testing.assert_close(actual[:, :3], other[:, :3], rtol=0, atol=0)
    assert any(name.startswith("recurrent.") for name, _ in model.named_parameters())
    if architecture == "lstm": assert isinstance(model.recurrent, torch.nn.LSTM)
    if architecture == "tcn":
        assert sum(isinstance(m, torch.nn.Conv1d) for m in model.modules()) == 4
        assert not any(isinstance(m, (torch.nn.GRU, torch.nn.LSTM)) for m in model.modules())


@pytest.mark.parametrize("architecture", hybrid.SPECS)
def test_saved_resume_sibling_and_nonmutating_measurement(architecture, tmp_path):
    pytest.importorskip("torch")
    from scripts.hybrid_preflight import profile
    cfg = tiny(architecture); data, _ = _data(cfg)
    receipt = profile(cfg, data, tmp_path/f"profile-{architecture}.pt", cutoff=4, stop=8)
    assert all(receipt["verification"].values())
    assert set(receipt["gradient"]) == set(GRAD_FEATURES+ADAM_FEATURES)
    assert all(np.isfinite(value) for value in receipt["gradient"].values())
    assert len(list(tmp_path.glob("*.pt"))) == 1
    with pytest.raises(FileExistsError): profile(cfg, data, tmp_path/f"profile-{architecture}.pt", cutoff=4, stop=8)


def test_restore_rejects_other_architecture_checkpoint():
    pytest.importorskip("torch")
    cfg = tiny("lstm"); data, _ = _data(cfg)
    obj = hybrid.engine(cfg, data); obj.train_to(2)
    changed = copy.deepcopy(cfg); changed["metadata"]["architecture"] = "tcn"
    with pytest.raises(ValueError, match="configuration hash"):
        hybrid.engine(changed, data, obj.snapshot())


@pytest.mark.parametrize("architecture", hybrid.SPECS)
def test_cuda_resume_when_available(architecture, tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available(): pytest.skip("Requires the actual CUDA device")
    from scripts.hybrid_preflight import profile
    cfg = tiny(architecture, "cuda"); data, _ = _data(cfg)
    assert profile(cfg, data, tmp_path/f"{architecture}.pt", cutoff=4, stop=8)["checks"] == "passed"

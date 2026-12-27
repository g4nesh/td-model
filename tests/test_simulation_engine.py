from copy import deepcopy

import pytest

from tdmodel import simulation_engine as se
from tdmodel.branching import _assert_equal, _data
from tdmodel.horizon_collect import ScheduledEngine


def row(architecture, steps=6400):
    return dict(architecture=architecture, cell=architecture, steps=steps, lr=.001, wd=.075,
                seed=170000, schedule="cosine", run_id="fixture-"+architecture)


def tiny(architecture, device="cpu"):
    cfg = se.config(row(architecture), device=device)
    cfg["threads"] = 1
    cfg["model"].update(width=8, layers=2, heads=2, context_length=8)
    if architecture == "rope_decoder": cfg["model"]["ff_hidden"] = 16
    cfg["training"].update(steps=8, warmup_steps=1, batch_size=2, eval_every=2, eval_batches=1)
    cfg["data"] = dict(kind="synthetic", name="synthetic-byte-fixture", length=256)
    return cfg


@pytest.mark.parametrize("architecture", se.SPECS)
@pytest.mark.parametrize("steps", (6400,12800))
def test_configuration_keeps_training_budget_and_parameter_scale(architecture,steps):
    cfg = se.config(row(architecture,steps))
    assert cfg["model"]["context_length"]*cfg["training"]["batch_size"] == 512
    assert cfg["training"]["steps"] == steps and cfg["training"]["warmup_steps"] == steps//20
    assert cfg["metadata"] == dict(architecture=architecture,schedule="cosine")
    assert 4_000_000 < se.SPECS[architecture]["parameters"] < 5_000_000


@pytest.mark.parametrize("change", [dict(architecture="gru"),dict(cell="wrong"),dict(lr=True),
                                    dict(seed=-1),dict(steps=False),dict(schedule="linear")])
def test_invalid_config_rejected_before_torch(change):
    with pytest.raises(ValueError):se.config({**row("gated_cnn"),**change})


def test_rotary_requires_even_head_dimension_and_supported_device():
    cfg = tiny("rope_decoder");cfg["model"].update(width=6,heads=2)
    with pytest.raises(ValueError,match="even"):se._validate(cfg)
    with pytest.raises(ValueError,match="CPU and CUDA"):se.config(row("gated_cnn"),device="mps")


@pytest.mark.parametrize("architecture",se.SPECS)
def test_exact_counts_cpu_rng_and_untied_head(architecture):
    torch=pytest.importorskip("torch")
    cfg=se.config(row(architecture));cfg["device"]="cuda:999"
    before=torch.get_rng_state().clone()
    assert se.count(cfg) == se.SPECS[architecture]["parameters"]
    assert torch.equal(before,torch.get_rng_state())
    cfg=tiny(architecture);data,_=_data(cfg);obj=se.engine(cfg,data)
    assert isinstance(obj,ScheduledEngine)
    assert obj.model.tokens.weight.data_ptr() != obj.model.output.weight.data_ptr()


@pytest.mark.parametrize("architecture",se.SPECS)
def test_strict_forward_and_backward_causality(architecture):
    torch=pytest.importorskip("torch")
    cfg=tiny(architecture);data,_=_data(cfg);model=se.engine(cfg,data).model.eval()
    first=torch.tensor([[1,2,3,4,5,6]])
    changed=torch.tensor([[1,2,3,40,50,60]])
    logits=model(first);other=model(changed)
    assert logits.shape == (1,6,256)
    torch.testing.assert_close(logits[:,:3],other[:,:3],rtol=0,atol=0)
    logits[:,:3].square().sum().backward()
    assert torch.count_nonzero(model.tokens.weight.grad[4:7]).item() == 0
    assert torch.count_nonzero(model.tokens.weight.grad[1:4]).item() > 0
    with pytest.raises(ValueError,match="context_length"):model(torch.zeros((1,9),dtype=torch.long))
    if architecture == "rope_decoder":
        assert any("rope_cos" in name for name,_ in model.named_buffers())
        assert not any(isinstance(m,torch.nn.TransformerEncoderLayer) for m in model.modules())


def check_resume(architecture, device, path):
    torch=pytest.importorskip("torch")
    cfg=tiny(architecture,device);data,_=_data(cfg)
    original=se.engine(cfg,data);original.train_to(4)
    checkpoint=original.snapshot();untouched=deepcopy(checkpoint)
    torch.save(checkpoint,path)
    original.train_to(8);expected=original.snapshot()
    restored=se.engine(cfg,data,torch.load(path,map_location="cpu",weights_only=False));restored.train_to(8)
    _assert_equal(expected,restored.snapshot(),0.)
    sibling=se.engine(cfg,data,checkpoint);sibling.action={"lr_multiplier":.5,"wd_multiplier":2.};sibling.train_to(8)
    again=se.engine(cfg,data,checkpoint);again.train_to(8)
    _assert_equal(expected,again.snapshot(),0.);_assert_equal(untouched,checkpoint,0.)
    _assert_equal(checkpoint,torch.load(path,map_location="cpu",weights_only=False),0.)
    changed=deepcopy(cfg);changed["metadata"]["architecture"]="gated_cnn" if architecture == "rope_decoder" else "rope_decoder"
    changed["model"].update(ff_hidden=16,kernel_size=5)
    with pytest.raises(ValueError,match="configuration hash"):se.engine(changed,data,checkpoint)


@pytest.mark.parametrize("architecture",se.SPECS)
def test_full_state_resume_and_sibling_isolation(architecture,tmp_path):
    check_resume(architecture,"cpu",tmp_path/"checkpoint.pt")


@pytest.mark.parametrize("architecture",se.SPECS)
def test_existing_state_measurement_is_unchanged_and_read_only(architecture):
    torch=pytest.importorskip("torch")
    from tdmodel.transition_state import measure, GRAD_FEATURES, ADAM_FEATURES
    cfg=tiny(architecture);data,_=_data(cfg);obj=se.engine(cfg,data);obj.train_to(2)
    before=obj.snapshot();gradients=[p.grad.clone() for p in obj.model.parameters()]
    features=measure(obj)
    _assert_equal(before,obj.snapshot(),0.)
    assert set(features) == set(GRAD_FEATURES+ADAM_FEATURES)
    assert 0 <= features["grad_recurrent_energy_fraction"] <= 1+1e-12
    assert any(name.startswith("recurrent.") for name,_ in obj.model.named_parameters())
    for old,parameter in zip(gradients,obj.model.parameters()):
        torch.testing.assert_close(old,parameter.grad,rtol=0,atol=0)


@pytest.mark.parametrize("architecture",se.SPECS)
def test_cuda_backward_resume_and_siblings_when_available(architecture,tmp_path):
    torch=pytest.importorskip("torch")
    if not torch.cuda.is_available():pytest.skip("Actual CUDA preflight requires a GPU")
    check_resume(architecture,"cuda",tmp_path/"checkpoint.pt")

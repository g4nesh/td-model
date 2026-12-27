from copy import deepcopy

import numpy as np
import pytest

from tdmodel import gap_engine as ge
from tdmodel import transfer_engine
from tdmodel.branching import _assert_equal


COUNTS = {("causal_mixer",128):346880,("causal_mixer",192):708608,
          ("ema_ssm",128):429312,("ema_ssm",192):914304}


def row(arch="causal_mixer",width=128):
    return dict(architecture=arch,cell=arch,width=width,lr=.001,wd=.075,schedule="cosine",
                dataset="synthetic-gap-fixture",steps=40,seed=183000,run_id="fixture",
                train_bytes=256,parameters=ge.parameters(arch,width))


def data():
    return dict(train=np.arange(256,dtype=np.int64),validation=np.arange(300,dtype=np.int64)%251)


@pytest.mark.parametrize("arch,width",COUNTS)
def test_parameter_count_and_full_config_binding(arch,width):
    r=row(arch,width);cfg=ge.config(r,device="cpu")
    assert ge.parameters(arch,width)==COUNTS[arch,width]==cfg["model"]["parameters"]
    assert cfg["model"]["width"]==width and cfg["model"]["ff_hidden"]==4*width
    assert cfg["model"]["layers"]==2 and cfg["model"]["heads"]==8
    assert cfg["data"]["train_bytes"]==256 and cfg["data"]["name"]==r["dataset"]
    assert cfg["training"]["batch_size"]*cfg["training"]["eval_batches"]*cfg["model"]["context_length"]==8192


@pytest.mark.parametrize("changes",[dict(width=64),dict(width=True),dict(parameters=1),dict(parameters=True),
                                    dict(train_bytes=65),dict(train_bytes=True),dict(cell="other")])
def test_invalid_rows_rejected(changes):
    with pytest.raises(ValueError):ge.config({**row(),**changes})


@pytest.mark.parametrize("changes",[dict(layers=3),dict(heads=4),dict(ff_hidden=256),dict(parameters=1)])
def test_changed_dimensions_rejected_before_torch(changes):
    cfg=ge.config(row(),device="cpu");cfg["model"].update(changes)
    with pytest.raises(ValueError,match="binding"):ge.engine(cfg,data())


def test_training_bytes_are_checked_without_slicing():
    cfg=ge.config(row(),device="cpu");arrays=data();arrays["train"]=arrays["train"][:-1]
    with pytest.raises(ValueError,match="length"):ge.engine(cfg,arrays)
    cfg["training"]["eval_batches"]=4
    with pytest.raises(ValueError,match="8192"):ge.engine(cfg,data())


@pytest.mark.parametrize("arch,width",COUNTS)
def test_analytic_count_matches_frozen_torch_model_without_rng_effect(arch,width):
    torch=pytest.importorskip("torch");cfg=ge.config(row(arch,width),device="cuda:999")
    before=torch.get_rng_state().clone()
    assert transfer_engine.count(cfg)==ge.parameters(arch,width)
    assert torch.equal(before,torch.get_rng_state())


def evaluate_unchanged(obj):
    torch=pytest.importorskip("torch")
    # Test mixed modes as well as sampler, moments, all RNGs, counters and weights.
    obj.model.train();obj.model.norm.eval()
    modes=[m.training for m in obj.model.modules()]
    before=obj.snapshot();grads=[None if p.grad is None else p.grad.clone() for p in obj.model.parameters()]
    for split in ("train","validation"):
        first=obj.evaluate(split);second=obj.evaluate(split)
        assert np.isfinite(first) and first==second
        _assert_equal(before,obj.snapshot(),0.)
        assert [m.training for m in obj.model.modules()]==modes
    for old,p in zip(grads,obj.model.parameters()):
        if old is None:assert p.grad is None
        else:torch.testing.assert_close(old,p.grad,rtol=0,atol=0)
    with pytest.raises(ValueError,match="train and validation"):obj.evaluate("test")
    obj.model.train()


def restoration(arch,width,device,path):
    torch=pytest.importorskip("torch");cfg=ge.config(row(arch,width),device=device);cfg["threads"]=1
    arrays=data();obj=ge.engine(cfg,arrays)
    assert isinstance(obj,transfer_engine.TransferEngine)
    assert obj.optimizer.defaults["foreach"] is False
    obj.train_to(2);evaluate_unchanged(obj)
    saved=obj.snapshot();untouched=deepcopy(saved)
    assert saved["optimizer"]["state"] and all("exp_avg" in state and "exp_avg_sq" in state for state in saved["optimizer"]["state"].values())
    torch.save(saved,path);obj.train_to(4);expected=obj.snapshot()
    restored=ge.engine(cfg,arrays,torch.load(path,map_location="cpu",weights_only=False));restored.train_to(4)
    _assert_equal(expected,restored.snapshot(),0.)
    b=ge.engine(cfg,arrays,saved);b.action={"lr_multiplier":.5,"wd_multiplier":2.};b.train_to(4)
    again=ge.engine(cfg,arrays,saved);again.train_to(4)
    _assert_equal(expected,again.snapshot(),0.);_assert_equal(saved,untouched,0.)
    _assert_equal(saved,torch.load(path,map_location="cpu",weights_only=False),0.)
    sibling_model=b.snapshot()["model"]
    assert any(not torch.equal(expected["model"][name],sibling_model[name]) for name in expected["model"])
    changed=deepcopy(cfg);changed["data"]["train_bytes"]=257
    other={**arrays,"train":np.arange(257,dtype=np.int64)%256}
    with pytest.raises(ValueError,match="configuration hash"):ge.engine(changed,other,saved)


@pytest.mark.parametrize("arch,width",COUNTS)
def test_cpu_evaluation_and_full_optimizer_restore(arch,width,tmp_path):
    restoration(arch,width,"cpu",tmp_path/"checkpoint.pt")


@pytest.mark.parametrize("arch,width",COUNTS)
def test_cuda_evaluation_and_full_optimizer_restore(arch,width,tmp_path):
    torch=pytest.importorskip("torch")
    if not torch.cuda.is_available():pytest.skip("Actual-device CUDA verification requires GPU")
    restoration(arch,width,"cuda",tmp_path/"checkpoint.pt")

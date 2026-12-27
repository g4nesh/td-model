from copy import deepcopy

import pytest

from tdmodel import transfer_engine as te
from tdmodel.branching import _assert_equal, _data
from tdmodel.horizon_collect import ScheduledEngine


def row(architecture):
    return dict(architecture=architecture, cell=architecture, dataset="fresh-byte-dataset", steps=6400,
                lr=.001, wd=.075, seed=180000, schedule="cosine", run_id="fixture-"+architecture)


def tiny(architecture, device="cpu"):
    cfg=te.config(row(architecture),device=device)
    cfg["threads"]=1
    cfg["model"].update(width=8,layers=2,heads=2,context_length=8,ff_hidden=16)
    cfg["training"].update(steps=8,warmup_steps=1,batch_size=2,eval_every=2,eval_batches=1)
    cfg["data"]=dict(kind="synthetic",name="synthetic-byte-fixture",length=256)
    return cfg


@pytest.mark.parametrize("architecture",te.SPECS)
def test_configuration_and_analytic_parameter_count(architecture):
    cfg=te.config(row(architecture));s=cfg["model"];w,h,t=s["width"],s["ff_hidden"],s["context_length"]
    temporal=2*t*t+2*t if architecture=="causal_mixer" else 3*w*w+3*w
    count=512*w+2*w+s["layers"]*(4*w+temporal+2*w*h+h+w)
    assert count==te.SPECS[architecture]["parameters"]
    assert 5_000_000 <= count <= 6_000_000
    assert cfg["data"]["name"]==row(architecture)["dataset"]
    assert cfg["model"]["context_length"]*cfg["training"]["batch_size"]==512
    assert cfg["training"]["warmup_steps"]==320
    counts=[s["parameters"] for s in te.SPECS.values()]
    assert max(counts)/min(counts)<1.05


@pytest.mark.parametrize("change",[dict(architecture="gru"),dict(cell="wrong"),dict(dataset=""),dict(dataset=None),
                                    dict(lr=True),dict(wd=-1),dict(seed=-1),dict(steps=False),dict(schedule="linear")])
def test_invalid_row_rejected(change):
    with pytest.raises(ValueError):te.config({**row("causal_mixer"),**change})


def test_invalid_model_and_device_rejected():
    cfg=tiny("ema_ssm");cfg["model"]["heads"]=3
    with pytest.raises(ValueError,match="heads"):te._validate(cfg)
    with pytest.raises(ValueError,match="CPU and CUDA"):te.config(row("causal_mixer"),device="mps")


@pytest.mark.parametrize("architecture",te.SPECS)
def test_torch_count_rng_and_untied_parameters(architecture):
    torch=pytest.importorskip("torch")
    cfg=te.config(row(architecture),device="cuda:999");before=torch.get_rng_state().clone()
    assert te.count(cfg)==te.SPECS[architecture]["parameters"]
    assert torch.equal(before,torch.get_rng_state())
    model=te._new_model(tiny(architecture))
    assert model.tokens.weight.data_ptr()!=model.output.weight.data_ptr()
    assert all(p.dtype==torch.float32 for p in model.parameters())
    assert not any(isinstance(m,(torch.nn.Conv1d,torch.nn.MultiheadAttention,torch.nn.GRU,torch.nn.LSTM)) for m in model.modules())


@pytest.mark.parametrize("architecture",te.SPECS)
def test_forward_backward_causality_and_short_context(architecture):
    torch=pytest.importorskip("torch")
    cfg=tiny(architecture);data,_=_data(cfg);model=te.engine(cfg,data).model.eval()
    first=torch.tensor([[1,2,3,4,5,6]])
    logits=model(first);changed=model(torch.tensor([[1,2,3,40,50,60]]))
    torch.testing.assert_close(logits[:,:3],changed[:,:3],rtol=0,atol=0)
    torch.testing.assert_close(logits[:,:3],model(first[:,:3]),rtol=1e-6,atol=1e-6)
    logits[:,:3].square().sum().backward()
    assert torch.count_nonzero(model.tokens.weight.grad[4:7]).item()==0
    assert torch.count_nonzero(model.tokens.weight.grad[1:4]).item()>0
    if architecture=="causal_mixer":
        for block in model.recurrent:
            assert torch.count_nonzero(block.temporal.first.weight.grad.triu(1)).item()==0
    with pytest.raises(ValueError,match="context_length"):model(torch.zeros((1,9),dtype=torch.long))


def test_exponential_bank_matches_explicit_zero_state_recurrence():
    torch=pytest.importorskip("torch")
    model=te._new_model(tiny("ema_ssm"));bank=model.recurrent[0].temporal.trace_bank
    x=torch.arange(8,dtype=torch.float32);decay=1-bank[:,0,0];state=torch.zeros(2);expected=[]
    for value in x:
        state=decay*state+(1-decay)*value;expected.append(state.clone())
    torch.testing.assert_close(bank@x,torch.stack(expected,dim=1),rtol=1e-6,atol=1e-6)
    assert torch.count_nonzero(bank.triu(1)).item()==0
    assert not bank.requires_grad


def resume(architecture,device,path):
    torch=pytest.importorskip("torch");cfg=tiny(architecture,device);data,_=_data(cfg)
    obj=te.engine(cfg,data);assert isinstance(obj,ScheduledEngine)
    obj.train_to(4);checkpoint=obj.snapshot();untouched=deepcopy(checkpoint)
    torch.save(checkpoint,path);obj.train_to(8);expected=obj.snapshot()
    restored=te.engine(cfg,data,torch.load(path,map_location="cpu",weights_only=False));restored.train_to(8)
    _assert_equal(expected,restored.snapshot(),0.)
    sibling=te.engine(cfg,data,checkpoint);sibling.action={"lr_multiplier":.5,"wd_multiplier":2.};sibling.train_to(8)
    again=te.engine(cfg,data,checkpoint);again.train_to(8)
    _assert_equal(expected,again.snapshot(),0.);_assert_equal(untouched,checkpoint,0.)
    _assert_equal(checkpoint,torch.load(path,map_location="cpu",weights_only=False),0.)
    changed=deepcopy(cfg);changed["data"]["name"]="other-dataset"
    with pytest.raises(ValueError,match="configuration hash"):te.engine(changed,data,checkpoint)


@pytest.mark.parametrize("architecture",te.SPECS)
def test_cpu_restore_and_sibling_isolation(architecture,tmp_path):
    resume(architecture,"cpu",tmp_path/"checkpoint.pt")


@pytest.mark.parametrize("architecture",te.SPECS)
def test_cuda_backward_restore_and_siblings(architecture,tmp_path):
    torch=pytest.importorskip("torch")
    if not torch.cuda.is_available():pytest.skip("Actual CUDA preflight requires a GPU")
    resume(architecture,"cuda",tmp_path/"checkpoint.pt")

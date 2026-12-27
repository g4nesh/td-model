"""Mechanism, causal isolation and exact resume checks for both held-out byte LMs."""
from copy import deepcopy
import os

import numpy as np
import pytest

from tdmodel import portfolio_engine as pe
from tdmodel.branching import _assert_equal


COUNTS = {"alibi_gqa": 412800, "depthwise_tcn": 415616}


def row(arch):
    return dict(architecture=arch, cell=arch, width=128, lr=.0026, wd=.075,
                dataset="synthetic-portfolio-fixture", steps=40, seed=72710,
                schedule="cosine", run_id="fixture", train_bytes=512, parameters=COUNTS[arch])


def data():
    return dict(train=np.arange(512, dtype=np.int64) % 83,
                validation=np.arange(8297, dtype=np.int64) % 83)


@pytest.mark.parametrize("arch", COUNTS)
def test_contract(arch):
    cfg = pe.config(row(arch))
    assert tuple(COUNTS) == pe.ARCH and pe.WIDTHS == (128,)
    assert cfg["model"]["parameters"] == pe.parameters(arch, 128) == COUNTS[arch]
    assert cfg["model"]["layers"] == 2 and cfg["model"]["context_length"] == 64
    assert cfg["model"]["ff_hidden"] == 512 and cfg["model"]["width"] == 128
    train = cfg["training"]
    assert train["batch_size"] * train["eval_batches"] * cfg["model"]["context_length"] == 8192
    assert train["eval_every"] == train["steps"] == 40 and train["warmup_steps"] == 2
    assert cfg["data"]["name"] == row(arch)["dataset"] and cfg["data"]["train_bytes"] == 512
    assert cfg["device"] == "cuda" and cfg["precision"] == "float32"


@pytest.mark.parametrize("change", [
    {"cell": "other"}, {"architecture": "other"}, {"width": True}, {"width": 192},
    {"parameters": 412800.0}, {"parameters": 42}, {"train_bytes": 65}, {"train_bytes": True},
    {"dataset": ""}, {"steps": 19}, {"seed": -1}, {"schedule": "unknown"},
    {"lr": float("nan")}, {"lr": 0.0}, {"wd": -1.0},
])
def test_invalid_row(change):
    with pytest.raises(ValueError):
        pe.config({**row("alibi_gqa"), **change})


def test_data_and_architecture_binding_before_torch():
    cfg = pe.config(row("depthwise_tcn"), device="cpu")
    with pytest.raises(ValueError, match="training length"):
        pe.engine(cfg, dict(data(), train=data()["train"][:-1]))
    with pytest.raises(ValueError, match="Validation"):
        pe.engine(cfg, dict(data(), validation=data()["validation"][:65]))
    for key, val in (("kernel_size", 3), ("dilations", [1, 4]), ("dilations", [True, 8]),
                     ("width", 192), ("conv_channels", 128), ("dropout", .3)):
        bad = deepcopy(cfg)
        bad["model"][key] = val
        with pytest.raises(ValueError):
            pe.engine(bad, data())
    cfg = pe.config(row("alibi_gqa"), device="cpu")
    cfg["model"]["kv_heads"] = 8
    with pytest.raises(ValueError, match="binding"):
        pe.engine(cfg, data())


@pytest.mark.parametrize("arch", COUNTS)
def test_suffix_cannot_change_prefix_and_last_position_can_see_full_context(arch):
    torch = pytest.importorskip("torch")
    model = pe.engine(pe.config(row(arch), device="cpu"), data()).model.eval()
    assert sum(p.numel() for p in model.parameters()) == COUNTS[arch]
    assert all(p.dtype == torch.float32 for p in model.parameters())
    tokens = torch.arange(128).view(2, 64)
    with torch.no_grad():
        logits = model(tokens)
        assert logits.shape == (2, 64, 256) and torch.isfinite(logits).all()
        for cutoff in (1, 7, 8, 15, 31, 63):
            changed = tokens.clone()
            changed[:, cutoff:] += 128
            assert torch.equal(logits[:, :cutoff], model(changed)[:, :cutoff])
            torch.testing.assert_close(logits[:, :cutoff], model(tokens[:, :cutoff]), atol=3e-6, rtol=1e-5)
        for bad in (tokens[0], tokens[:, :0], tokens[:0], torch.cat((tokens, tokens), dim=1)):
            with pytest.raises(ValueError, match="context"):
                model(bad)
    # Unique input bytes let the embedding gradient identify source positions.
    model(tokens[:1])[0, -1, 0].backward()
    assert (model.tokens.weight.grad[:64].abs().sum(-1) > 0).all()
    assert not model.tokens.weight.grad[64:].count_nonzero()


def test_grouping_mask_and_distance_bias_against_head_by_head_attention():
    torch = pytest.importorskip("torch")
    obj = pe.engine(pe.config(row("alibi_gqa"), device="cpu"), data())
    layer = obj.model.recurrent[0].temporal
    with torch.no_grad():
        x = torch.randn(2, 13, 128)
        q, k, v = layer.qkv(x).split((128, 32, 32), dim=-1)
        lags = torch.arange(13)[:, None] - torch.arange(13)[None, :]
        outputs = []
        for h in range(8):
            qh = q.chunk(8, -1)[h]
            kh, vh = k.chunk(2, -1)[h//4], v.chunk(2, -1)[h//4]
            score = qh @ kh.transpose(-2, -1)/4 - lags*(2.0**(-h-1))
            outputs.append(score.masked_fill(lags < 0, -torch.inf).softmax(-1) @ vh)
        expected = layer.output(torch.cat(outputs, dim=-1))
        torch.testing.assert_close(layer(x), expected, rtol=1e-5, atol=1e-6)


def test_convolution_matches_eight_tap_sum_at_each_dilation():
    torch = pytest.importorskip("torch")
    obj = pe.engine(pe.config(row("depthwise_tcn"), device="cpu"), data())
    with torch.no_grad():
        x = torch.randn(2, 64, 128)
        for block, dilation in zip(obj.model.recurrent, (1, 8), strict=True):
            layer = block.temporal
            conv = layer.depthwise
            assert conv.groups == conv.in_channels == conv.out_channels == 160
            h = layer.expand(x)
            y = conv.bias.expand_as(h).clone()
            for i in range(8):
                shift = i*dilation
                y[:, shift:] += h[:, :64-shift]*conv.weight[:, 0, 7-i]
            expected = layer.output(torch.nn.functional.silu(y))
            torch.testing.assert_close(layer(x), expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("arch", COUNTS)
def test_float32_eval_isolation_exact_resume_and_siblings(arch, device, tmp_path):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("Actual-device verification requires CUDA")
    cfg = pe.config(row(arch), device=device)
    arrays = data()
    obj = pe.engine(cfg, arrays)
    assert torch.are_deterministic_algorithms_enabled()
    if device == "cuda":
        assert os.environ["CUBLAS_WORKSPACE_CONFIG"] in (":4096:8", ":16:8")
        assert torch.backends.cudnn.deterministic and not torch.backends.cudnn.benchmark
        assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
    assert obj.optimizer.defaults["foreach"] is False
    obj.train_to(2)
    obj.model.norm.eval()
    modes = [m.training for m in obj.model.modules()]
    before = obj.snapshot()
    grads = [p.grad.clone() for p in obj.model.parameters()]
    for split in ("train", "validation"):
        assert obj.evaluate(split) == obj.evaluate(split)
        _assert_equal(obj.snapshot(), before, 0.)
        assert [m.training for m in obj.model.modules()] == modes
        for grad, p in zip(grads, obj.model.parameters()):
            assert torch.equal(grad, p.grad)
    with pytest.raises(ValueError):
        obj.evaluate("test")
    obj.model.train()
    saved = tmp_path/"parent.pt"
    torch.save(before, saved)
    assert before["optimizer"]["state"]
    assert all("exp_avg" in s and "exp_avg_sq" in s for s in before["optimizer"]["state"].values())
    obj.train_to(4)
    expected = obj.snapshot()
    assert expected["samples_consumed"] == 4*8
    parent = torch.load(saved, map_location="cpu", weights_only=False)
    for changed in (False, True, False):
        new = pe.engine(cfg, arrays, parent)
        if changed:
            new.action = {"lr_multiplier": .5, "wd_multiplier": 2.}
        new.train_to(4)
        result = new.snapshot()
        if changed:
            assert not torch.equal(expected["model"]["output.weight"], result["model"]["output.weight"])
        else:
            _assert_equal(expected, result, 0.)
        _assert_equal(parent, before, 0.)
    mismatch = pe.config(dict(row(arch), lr=.0041), device=device)
    with pytest.raises(ValueError, match="configuration hash"):
        pe.engine(mismatch, arrays, parent)

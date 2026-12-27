"""Check both full-size models on each physical device before any target training."""
import os
from pathlib import Path
import platform
import sys
import time

from tdmodel import simulation_engine as se
from tdmodel.branching import _assert_equal, _configure_runtime
from tdmodel.horizon_collect import now
from tdmodel.trajectory_collect import _save_checkpoint, file_sha, load_data, write_json
from tdmodel.transition_state import measure


def profile(root, arch, data, metadata):
    cfg = se.config(dict(architecture=arch, cell=arch, steps=320, lr=.001, wd=.075,
                         seed=160100, schedule="cosine", run_id="profile"))
    torch = _configure_runtime(cfg)
    start = time.monotonic()
    output = root / arch
    a = se.engine(cfg, data)
    count = sum(p.numel() for p in a.model.parameters())
    if count != se.SPECS[arch]["parameters"]:
        raise ValueError("parameter count")
    a.train_to(64)
    saved = a.snapshot()
    gradients = [p.grad.clone() for p in a.model.parameters()]
    state = measure(a)
    _assert_equal(saved, a.snapshot(), 0.)
    _assert_equal(gradients, [p.grad for p in a.model.parameters()], 0.)
    path = output.with_suffix(".pt")
    _save_checkpoint(path, saved)
    digest = file_sha(path)
    restored = torch.load(path, map_location="cpu", weights_only=False)
    _assert_equal(saved, restored, 0.)
    begin = time.monotonic()
    a.train_to(160)
    elapsed = time.monotonic()-begin
    expected = a.snapshot()
    for changed in (False, True, False):
        other = se.engine(cfg, data, restored)
        if changed:
            other.action = {"lr_multiplier": .5, "wd_multiplier": 2.}
            other.train_to(80)
        else:
            other.train_to(160)
            _assert_equal(expected, other.snapshot(), 0.)
        del other
    _assert_equal(saved, restored, 0.)
    if file_sha(path) != digest:
        raise ValueError("parent mutated")
    write_json(output.with_suffix(".json"), dict(
        status="passed", checks=["snapshot", "gradients", "resume", "A-B-A", "parent"], atol=0,
        config=cfg, parameters=count, checkpoint_sha256=digest, state=state, data=metadata,
        curve=expected["curve"], elapsed_s=time.monotonic()-start, updates_per_s=96/elapsed,
        device=torch.cuda.get_device_name(), gpu=os.environ["CUDA_VISIBLE_DEVICES"],
        python=platform.python_version(), torch=str(torch.__version__), cuda=torch.version.cuda,
        engine=file_sha(se.__file__), finished=now()))


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    directory.mkdir(parents=True)
    corpus, info = load_data("data/gpu-poc-text-20261120")
    for architecture in se.SPECS:
        profile(directory, architecture, corpus, info)

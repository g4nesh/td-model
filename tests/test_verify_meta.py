from copy import deepcopy
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import verify_meta as vm
from scripts.verify_transition import STATE
from tdmodel.architecture_collect import config


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, allow_nan=False))


def state():
    return {key: .5 if key.endswith("cosine") or key == "grad_recurrent_energy_fraction" else 1.
            for key in STATE}


def predict(model, visible):
    assert set(visible) == {"cell", "lr", "schedule", "loss", "state"}
    assert len(visible["loss"]) == 5 and len(visible["state"]) == 4
    return {method: [visible["loss"][-1]-.025*i+offset for i in range(16)]
            for method, offset in (("frozen_20", 0.), ("last_alignment", .01), ("recipe_mean", .02))}


@pytest.fixture
def complete(tmp_path, monkeypatch):
    """All artifact checks use small synthetic files; no real study is opened."""
    repo = tmp_path/"repo"; root = repo/"runs"/"synthetic-meta"; old = root.parent/vm.OLD_NAME
    root.mkdir(parents=True); old.mkdir()
    methods = sorted(predict({}, dict(cell="gru_large", lr=.001, schedule="flat", loss=[4.]*5, state=[state()]*4)))
    source = repo/"scripts/frozen.py"; source.parent.mkdir(parents=True); source.write_text("# fixture\n")
    shell = repo/"scripts/runner.sh"; shell.write_text("#!/bin/sh\n")
    sources = {"scripts/frozen.py": vm.digest(source), "scripts/runner.sh": vm.digest(shell)}
    for name in ("architecture-study-2026-12-26", "architecture-transfer-2026-12-26"):
        for filename, rate, seed in (("plan.json", .0003, 94000), ("calibration.json", .0009, 95000), ("profile.json", .001, 96000)):
            write(root.parent/name/filename, [dict(architecture="gru", lr=rate, seed=seed)])
    previous = {name: vm.old_plan(name) for name in ("development", "targets")}
    write(old/"plan.json", previous)
    development = {}
    for binding in previous["development"]:
        path = old/"development"/(binding["run_id"]+".json")
        write(path, {**binding, "status": "completed", "completed_utc": "2026-01-01T00:00:00+00:00"})
        development[binding["run_id"]] = vm.digest(path)
    historical = {"development_sha256": "c"*64}
    centered = {"development_sha256": "c"*64, "frozen_weights": [.25]}
    extra = {"development_sha256": "c"*64, "training_ids": sorted(development), "weights": [.125]}
    write(old/"model.json", historical)
    published = repo/"reports"/vm.OLD_NAME
    write(published/"centered.json", {"predictor": centered})
    write(published/"lock.json", {"model": vm.digest(old/"model.json"), "development": development})
    golden = []
    for row in previous["targets"]:
        x = dict(cell="gru_large", lr=row["lr"], schedule=row["schedule"], loss=[4.]*5, state=[state()]*4)
        write(old/"locks"/(row["run_id"]+"-160.json"), {"visible": x})
        golden.append(dict(run_id=row["run_id"], cutoff=160, block="loss", prediction=predict({}, x)["frozen_20"]))
    (published/"centered-predictions.jsonl").write_text("\n".join(json.dumps(r) for r in golden)+"\n")
    pins = {name: vm.digest(published/name) for name in ("centered.json", "centered-predictions.jsonl", "lock.json")}
    api = SimpleNamespace(PINNED=pins, FUNCTIONS={"scripts/frozen.py": sources["scripts/frozen.py"]},
                          targets=vm.targets, sources=lambda: sources,
                          fit_extra=lambda path: (deepcopy(extra), deepcopy(development)), predict=predict)
    model = dict(centered=centered, historical=historical, extra=extra)
    planned = dict(created="2027-01-01T00:00:00+00:00", sources=sources, cutoffs=[160], methods=methods,
                   query_steps=list(range(200, 801, 40)), targets=vm.targets(),
                   screen_lrs=[vm.RATES[i] for i in vm.SCREEN], confirm_lrs=[vm.RATES[i] for i in vm.CONFIRM])
    write(root/"plan.json", planned); write(root/"model.json", model)
    seal = dict(plan=vm.digest(root/"plan.json"), model=vm.digest(root/"model.json"), development=development,
                historical_sha256=vm.digest(old/"model.json"), published=pins,
                replay=dict(count=48, max_abs_error=0.), locked_utc="2027-01-01T00:00:01+00:00")
    write(root/"lock.json", seal)
    preserved = repo/"reports"/root.name
    write(preserved/"plan.json", planned); write(preserved/"lock.json", seal)
    lock_sha = vm.digest(root/"lock.json"); plan_sha = vm.digest(root/"plan.json")
    data, text = {}, {}
    for split in ("train", "validation"):
        path = repo/"data/gpu-poc-text-20261120"/(split+".txt"); path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(split+" tiny fixture")
        sha, size = vm.digest(path), path.stat().st_size
        data[split] = dict(path=str(path), sha256=sha, bytes=size); text[split] = sha, size
    monkeypatch.setattr(vm, "TEXT", text)
    for worker in (0, 1):
        cfg = config(dict(seed=97000+worker, lr=.001, schedule="cosine", width=270, layers=4, architecture="gru", wd=.075, steps=800))
        receipt = dict(unchanged_resume_equal=True, sibling_order_independent=True, checkpoint_unmodified=True,
                       architecture="gru", absolute_tolerance=0., device="cuda", fixture_config=cfg)
        write(root/f"restore{worker}.json", receipt)
        profile = dict(config=cfg, checks="passed", elapsed=1., gradient=state(), curve=[dict(step=s, value=4.) for s in (0, 40, 200)])
        write(root/f"profile{worker}.json", profile); write(old/f"profile{worker}.json", profile)
        write(root/f"env{worker}.json", dict(python="fixture", torch="fixture", cuda="fixture", gpu="fixture", numpy="fixture"))
        (root/f"profile{worker}.pt").write_bytes(b"fixture profile")
    combined = []
    for index, binding in enumerate(vm.targets()):
        rid = binding["run_id"]
        attempt = {**binding, "worker": index%4, "config": config(binding), "data": data,
                   "plan_sha256": plan_sha, "model_lock": lock_sha, "started_utc": "2027-01-01T00:00:02+00:00"}
        write(root/"attempts"/(rid+".json"), attempt)
        loss = [4.-.04*i+.001*(binding["seed"]%10) for i in range(21)]
        states = [state() for _ in range(4)]
        checkpoints = {}
        for step in (160, 800):
            path = root/"checkpoints"/f"{rid}-{step}.pt"; path.parent.mkdir(exist_ok=True)
            path.write_bytes((rid+str(step)).encode()); checkpoints[str(step)] = vm.digest(path)
        x = {"cell": "gru_large", "lr": binding["lr"], "schedule": binding["schedule"], "loss": loss[:5], "state": states}
        issued = dict(run_id=rid, cutoff=160, visible=x, forecasts=predict(model, x),
                      model_lock=lock_sha, checkpoint=checkpoints["160"], issued_utc="2027-01-01T00:00:03+00:00")
        issue_path = root/"locks"/f"{rid}-160.json"; write(issue_path, issued)
        telemetry = [dict(step=40*i, train_loss=4., gradient_norm=1., weight_norm=1.,
                          learning_rate=binding["lr"]*(1. if binding["schedule"] == "flat" else .1+.9*(1+math.cos(math.pi*(40*i-40)/760))/2)) for i in range(1, 21)]
        outcome = {**attempt, "loss": loss, "state": states, "telemetry": telemetry, "checkpoints": checkpoints,
                   "locks": {"160": dict(sha256=vm.digest(issue_path), resume_utc="2027-01-01T00:00:04+00:00")},
                   "status": "completed", "completed_utc": "2027-01-01T00:00:05+00:00", "elapsed_s": 3.}
        write(root/"targets"/(rid+".json"), outcome)
        combined.extend(dict(run_id=rid, cutoff=160, method=method, prediction=prediction)
                        for method, prediction in issued["forecasts"].items())
    (root/"predictions.jsonl").write_text("\n".join(json.dumps(r) for r in combined)+"\n")
    return root, repo, api


def test_complete_synthetic_audit_and_exclusive_output(complete):
    root, repo, api = complete
    report = vm.verify(root, repo=repo, api=api)
    assert report["target_runs"] == report["attempts"] == 96
    assert report["bound_checkpoints"] == 192 and report["warmup_equal_groups"] == 48
    assert report["forecast_vectors"] == 288
    assert report["maximum_prediction_error"] == report["fitting"]["maximum_extra_refit_error"] == 0.
    dest = repo/"fresh-report"
    assert vm.write_audit(root, dest, repo=repo, api=api)["status"] == "passed"
    with pytest.raises(ValueError, match="already exists"):
        vm.write_audit(root, dest, repo=repo, api=api)


@pytest.mark.parametrize("problem", ["checkpoint", "late_seal", "future_visible", "missing_attempt", "failed_attempt", "duplicate_prediction", "changed_prediction", "false_profile", "changed_plan", "changed_model"])
def test_rejects_tampering_and_incomplete_coverage(complete, problem):
    root, repo, api = complete
    rid = vm.targets()[0]["run_id"]
    if problem == "checkpoint": (root/"checkpoints"/f"{rid}-800.pt").write_bytes(b"changed")
    elif problem == "missing_attempt": (root/"attempts"/(rid+".json")).unlink()
    elif problem == "failed_attempt": write(root/"attempts"/(rid+".failed.json"), {"error": "fixture"})
    elif problem == "false_profile":
        path = root/"profile0.json"; item = vm.read(path); item["checks"] = "failed"; write(path, item)
    elif problem == "changed_plan":
        path = root/"plan.json"; item = vm.read(path); item["confirm_lrs"][0] = vm.RATES[0]; write(path, item)
    elif problem == "changed_model":
        path = root/"model.json"; item = vm.read(path); item["centered"]["frozen_weights"][0] += .001; write(path, item)
    elif problem in ("late_seal", "future_visible"):
        path = root/"locks"/f"{rid}-160.json"; item = vm.read(path)
        if problem == "late_seal": item["issued_utc"] = "2027-01-01T00:00:05+00:00"
        else: item["visible"]["loss"].append(3.)
        write(path, item)
        result = root/"targets"/(rid+".json"); record = vm.read(result)
        record["locks"]["160"]["sha256"] = vm.digest(path); write(result, record)
    else:
        path = root/"predictions.jsonl"; lines = path.read_text().splitlines()
        if problem == "duplicate_prediction": lines.append(lines[0])
        else:
            item = json.loads(lines[0]); item["prediction"][0] += .001; lines[0] = json.dumps(item)
        path.write_text("\n".join(lines)+"\n")
    with pytest.raises(ValueError): vm.verify(root, repo=repo, api=api)


@pytest.mark.parametrize("field", ["lr", "seed"])
def test_prior_rate_and_seed_collisions_fail(complete, field):
    root, repo, api = complete
    path = root.parent/"architecture-study-2026-12-26"/"plan.json"
    prior = vm.read(path); prior[0][field] = vm.targets()[0][field]; write(path, prior)
    with pytest.raises(ValueError, match="collides"):
        vm.verify(root, repo=repo, api=api)


def test_refit_cannot_silently_change_added_model(complete):
    root, repo, api = complete
    original = api.fit_extra
    def changed(path):
        model, hashes = original(path); model["weights"][0] += 1e-4
        return model, hashes
    api.fit_extra = changed
    with pytest.raises(ValueError, match="Numerical mismatch"):
        vm.verify(root, repo=repo, api=api)


def test_target_prediction_reconstruction_rejects_different_method(complete):
    root, repo, api = complete
    original = api.predict
    def changed(model, visible):
        result = original(model, visible)
        if visible["lr"] in vm.RATES: result["last_alignment"][0] += 1e-4
        return result
    api.predict = changed
    with pytest.raises(ValueError, match="Numerical mismatch"):
        vm.verify(root, repo=repo, api=api)

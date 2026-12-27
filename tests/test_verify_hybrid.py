from copy import deepcopy
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import verify_hybrid as vh
from scripts.verify_meta import check_freshness, prior_paths
from tdmodel.hybrid_engine import config, SPECS
from tests.test_verify_meta import complete as meta_fixture, state, write


def legacy_predict(model, x):
    return {name: [x["loss"][-1]-.025*i+offset for i in range(16)]
            for name,offset in (("frozen_20",0.),("pca",.03),("recipe_800",.02))}


def predict(model, legacy, x):
    assert set(x) == {"architecture","lr","schedule","loss","state"}
    assert len(x["loss"]) == 5 and len(x["state"]) == 4
    return {method:[x["loss"][-1]-.025*i+offset for i in range(16)]
            for method,offset in (("frozen_20",0.),("pca",.03),("recipe_1600",.02),("hybrid_primary",.01))}


@pytest.fixture
def complete(tmp_path,monkeypatch):
    # Reuse an entirely synthetic historical meta study, never actual outcomes.
    old,repo,_ = meta_fixture.__wrapped__(tmp_path,monkeypatch)
    root=old.parent/"synthetic-hybrid";root.mkdir()
    source_names=("tdmodel/transition_fit.py","scripts/transition_recheck.py","tdmodel/meta_methods.py")
    sources={}
    for name in source_names:
        path=repo/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text("# frozen fixture\n")
        sources[name]=vh.digest(path)
    published=repo/"reports"/old.name
    previous_plan=vh.read(published/"plan.json");previous_plan["sources"]=sources
    write(published/"plan.json",previous_plan);write(old/"plan.json",previous_plan)
    previous_lock=vh.read(published/"lock.json");previous_lock["plan"]=vh.digest(published/"plan.json")
    write(published/"lock.json",previous_lock);write(old/"lock.json",previous_lock)
    old_lock_sha=vh.digest(published/"lock.json")
    for binding in previous_plan["targets"]:
        path=old/"locks"/(binding["run_id"]+"-160.json");record=vh.read(path)
        x={k:v for k,v in record["visible"].items() if k != "cell"};x["architecture"]="gru"
        record["forecasts"]["meta_pca_state"]=legacy_predict({},x)["pca"]
        record["model_lock"]=old_lock_sha;write(path,record)
    legacy=vh.read(old/"model.json");write(root/"legacy.json",legacy)
    methods=sorted(predict({},legacy,dict(architecture="gru",lr=.001,schedule="flat",loss=[4.]*5,state=[state()]*4)))
    fit_calls=[]
    def fit(rows):
        fit_calls.append([(r["run_id"],r["architecture"]) for r in rows])
        assert len(rows) == 16 and all(r["architecture"] == "gru" for r in rows)
        return {"hybrid":{"training_ids":sorted(r["run_id"] for r in rows),"coefficients":[.25]},"means":[1.,2.]}
    api=SimpleNamespace(OLD=old.name,OLD_SHA=vh.digest(old/"model.json"),OLD_LOCK=old_lock_sha,
        sources=lambda:sources,methods=lambda:methods,design=vh.design,fit=fit,predict=predict,
        legacy_predict=legacy_predict)
    fresh=check_freshness([*prior_paths(root.parent),published/"plan.json"],vh.design("targets"))
    planned=dict(created="2027-02-01T00:00:00+00:00",sources=sources,legacy_sha256=api.OLD_SHA,
        legacy_lock_sha256=old_lock_sha,legacy_replay_max=0.,freshness=fresh,methods=methods,
        development=vh.design("development"),targets=vh.design("targets"),cutoff=320,
        prefix_steps=list(range(0,321,80)),query_steps=list(range(400,1601,80)))
    write(root/"plan.json",planned);plan_sha=vh.digest(root/"plan.json")
    data=vh.read(old/"targets"/(previous_plan["targets"][0]["run_id"]+".json"))["data"]
    def profiles(directory):
        env=dict(schema_version=1,created_utc="2027-02-01T00:00:00.5+00:00",device="cuda",
            deterministic_algorithms=True,cudnn_deterministic=True,cudnn_benchmark=False,
            cublas_workspace_config=":4096:8",python="fixture",torch="fixture",cuda="fixture",numpy="fixture",
            gpu="A100 fixture",visible_devices="1" if directory.name == "second" else "0",data=data,source_sha256=sources)
        write(directory/"env.json",env)
        for i,arch in enumerate(vh.ARCHITECTURES):
            row=dict(architecture=arch,cell=arch,steps=1600,lr=.001,wd=.075,seed=150000+i,schedule="cosine",run_id="profile-"+arch)
            cp=directory/f"profile-{arch}.pt";cp.write_bytes((arch+" preflight").encode())
            record=dict(schema_version=1,architecture=arch,config=config(row),checks="passed",absolute_tolerance=0.,
                verification={key:True for key in vh.VERIFY_FLAGS},parameters=SPECS[arch]["parameters"],gradient=state(),
                curve=[dict(step=step,value=4.) for step in (0,20,40,80,320)],
                checkpoint=dict(file=cp.name,sha256=vh.digest(cp),step=80),profile_stop_step=320,
                started_utc="2027-02-01T00:00:01+00:00",completed_utc="2027-02-01T00:00:02+00:00",
                elapsed_s=1.,prefix_s=.2,suffix_s=.4,state_s=.1,suffix_updates_per_second=600.,peak_allocated_cuda_bytes=1024,
                state_core_definition="causal convolution residual blocks including per-token norms" if arch == "tcn" else "recurrent stack",
                data=data,source_sha256=sources)
            write(directory/f"profile-{arch}.json",record)
    profiles(root)
    saved_rows={};combined=[]
    def stage(name,lock_sha):
        for i,binding in enumerate(vh.design(name)):
            rid=binding["run_id"];target=name == "targets"
            attempt={**binding,"stage":name,"worker":i%4,"config":config(binding),"data":data,
                     "plan_sha256":plan_sha,"model_lock":lock_sha,"started_utc":f"2027-02-01T00:00:{'08' if target else '03'}+00:00"}
            write(root/"attempts"/(rid+".json"),attempt)
            loss=[4.-.03*j+.001*(binding["seed"]%10) for j in range(21)]
            states=[state() for _ in range(4)];checkpoints={}
            for step in (320,1600):
                cp=root/"checkpoints"/f"{rid}-{step}.pt";cp.parent.mkdir(exist_ok=True);cp.write_bytes((rid+str(step)).encode());checkpoints[str(step)]=vh.digest(cp)
            x=dict(architecture=binding["architecture"],lr=binding["lr"],schedule=binding["schedule"],loss=loss[:5],state=states)
            forecasts=predict({},legacy,x) if target else {}
            receipt=dict(run_id=rid,cutoff=320,visible=x,forecasts=forecasts,model_lock=lock_sha,checkpoint=checkpoints["320"],
                issued_utc=f"2027-02-01T00:00:{'09' if target else '04'}+00:00")
            lp=root/"locks"/f"{rid}-320.json";write(lp,receipt)
            telemetry=[dict(step=j*80,train_loss=4.,gradient_norm=1.,weight_norm=1.,learning_rate=binding["lr"]*(1. if binding["schedule"] == "flat" else .1+.9*(1+math.cos(math.pi*(j*80-80)/1520))/2)) for j in range(1,21)]
            result={**attempt,"parameters":SPECS[binding["architecture"]]["parameters"],"loss":loss,"state":states,
                "checkpoints":checkpoints,"telemetry":telemetry,"seal":dict(sha256=vh.digest(lp),resume_utc=f"2027-02-01T00:00:{'10' if target else '05'}+00:00"),
                "status":"completed","completed_utc":f"2027-02-01T00:00:{'11' if target else '06'}+00:00","elapsed_s":3.}
            write(root/name/(rid+".json"),result);saved_rows[rid]=result
            if target: combined.extend(dict(run_id=rid,method=method,cutoff=320,prediction=value) for method,value in forecasts.items())
    stage("development",None)
    model=fit([saved_rows[r["run_id"]] for r in vh.design("development")]);write(root/"model.json",model);fit_calls.clear()
    seal=dict(plan=plan_sha,model=vh.digest(root/"model.json"),legacy=api.OLD_SHA,
        development={r["run_id"]:vh.digest(root/"development"/(r["run_id"]+".json")) for r in vh.design("development")},
        locked_utc="2027-02-01T00:00:07+00:00")
    write(root/"lock.json",seal);write(repo/"reports"/root.name/"plan.json",planned);write(repo/"reports"/root.name/"lock.json",seal)
    stage("targets",vh.digest(root/"lock.json"))
    (root/"predictions.jsonl").write_text("\n".join(json.dumps(r) for r in combined)+"\n")
    return root,repo,api,profiles,fit_calls


def test_complete_single_device_audit_and_new_output(complete):
    root,repo,api,_,calls=complete
    result=vh.verify(root,repo=repo,api=api)
    assert result["development_runs"] == 16 and result["target_runs"] == 72
    assert result["bound_collection_checkpoints"] == 176 and result["bound_preflight_checkpoints"] == 3
    assert result["seals"] == 88 and result["forecast_vectors"] == 288
    assert result["warmup_equal_groups"] == dict(development=8,targets=36)
    assert result["refit"]["maximum_absolute_error"] == result["prediction_replay"]["maximum_absolute_error"] == 0
    assert len(calls) == 1 and all(arch == "gru" for _,arch in calls[0])
    assert vh.write_audit(root,repo/"audit",repo=repo,api=api)["status"] == "passed"
    with pytest.raises(ValueError,match="already exists"):vh.write_audit(root,repo/"audit",repo=repo,api=api)


def test_second_complete_preflight_environment(complete):
    root,repo,api,profiles,_=complete
    profiles(root/"second")
    report=vh.verify(root,repo=repo,api=api)
    assert report["preflight_environments"] == 2 and report["bound_preflight_checkpoints"] == 6


@pytest.mark.parametrize("problem",["checkpoint","missing_target","failed_attempt","late_seal","future_visible","bad_profile",
                                     "new_arch_donor","changed_prediction","duplicate_prediction","plan_drift","wrong_state_core"])
def test_invalid_study_is_rejected(complete,problem):
    root,repo,api,_,_=complete;rid=vh.design("targets")[0]["run_id"]
    if problem == "checkpoint":(root/"checkpoints"/f"{rid}-320.pt").write_bytes(b"tamper")
    elif problem == "missing_target":(root/"targets"/(rid+".json")).unlink()
    elif problem == "failed_attempt":write(root/"attempts"/(rid+".failed.json"),{"error":"fixture"})
    elif problem in ("bad_profile","wrong_state_core"):
        path=root/"profile-tcn.json";record=vh.read(path)
        if problem == "bad_profile":record["verification"]["sibling_order_independent"]=False
        else:record["state_core_definition"]="recurrent stack"
        write(path,record)
    elif problem == "plan_drift":
        path=root/"plan.json";record=vh.read(path);record["cutoff"]=400;write(path,record)
    elif problem == "new_arch_donor":
        path=root/"development"/(vh.design("development")[0]["run_id"]+".json");record=vh.read(path);record["architecture"]="lstm";write(path,record)
    elif problem in ("late_seal","future_visible"):
        path=root/"locks"/f"{rid}-320.json";record=vh.read(path)
        if problem == "late_seal":record["issued_utc"]="2027-02-01T00:00:11+00:00"
        else:record["visible"]["loss"].append(3.)
        write(path,record)
        op=root/"targets"/(rid+".json");outcome=vh.read(op);outcome["seal"]["sha256"]=vh.digest(path);write(op,outcome)
    else:
        path=root/"predictions.jsonl";lines=path.read_text().splitlines()
        if problem == "duplicate_prediction":lines.append(lines[0])
        else:
            record=json.loads(lines[0]);record["prediction"][0]+=.01;lines[0]=json.dumps(record)
        path.write_text("\n".join(lines)+"\n")
    with pytest.raises(ValueError):vh.verify(root,repo=repo,api=api)


def test_refit_drift_and_numeric_tolerance(complete):
    root,repo,api,_,_=complete;original=api.fit
    def changed(rows):
        result=original(rows);result["hybrid"]["coefficients"][0]+=.001;return result
    api.fit=changed
    with pytest.raises(ValueError,match="Numerical mismatch"):vh.verify(root,repo=repo,api=api)
    comparison=vh.Comparison();comparison.same([1.],[1.+1e-9])
    with pytest.raises(ValueError):comparison.same([True],[1.])
    with pytest.raises(ValueError):comparison.same([1.],[1.01])


def test_prediction_drift_rejected(complete):
    root,repo,api,_,_=complete;original=api.predict
    def changed(model,legacy,x):
        result=original(model,legacy,x);result["hybrid_primary"][0]+=.001;return result
    api.predict=changed
    with pytest.raises(ValueError,match="Numerical mismatch"):vh.verify(root,repo=repo,api=api)

from collections import Counter
from copy import deepcopy
import hashlib
import json
import random
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import gap_stress_collect as stress
from tdmodel.trajectory_collect import file_sha


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))


def test_design_exact_menu_seeds_rng_and_balanced_workers():
    before=random.getstate();panels,rows=stress.design();assert random.getstate()==before
    assert len(panels)==16 and len(rows)==64 and len({r["seed"] for r in rows.values()})==16
    assert set(rows)=={f"S{j:02d}{rep}{letter}" for j in range(8) for rep in (0,1) for letter in "abcd"}
    for p,ids in panels.items():
        r=[rows[i] for i in ids]
        assert {x["lr"] for x in r}==set(stress.RATES) and {x["schedule"] for x in r}=={"cosine"}
        assert {x["seed"] for x in r}=={482000+2*int(p[1:3])+int(p[3])}
        assert all(x["steps"]==3200 and x["width"]==128 and x["wd"]==.075 for x in r)
    work=stress.allocation(dict(panels=panels,rows=rows))
    assert work==stress.allocation(dict(panels=panels,rows=rows))
    assert Counter(sum(work,[]))==Counter(list(rows))
    for i,batch in enumerate(work):
        assert len(batch)==8 and all(int(rid[3])==i//4 for rid in batch)
        assert {rows[rid]["architecture"] for rid in batch}==set(stress.ARCH)
        assert {rows[rid]["dataset"] for rid in batch}==set(stress.CORPORA)


@pytest.fixture
def parent_data(monkeypatch):
    values=np.arange(600000,dtype=np.int64)%256;validation=np.arange(5000,dtype=np.int64)%251
    meta=dict(dataset="war",manifest_sha256="1"*64,source_sha256="2"*64,unit="byte",
              train=dict(bytes=len(values),sha256=hashlib.sha256(values.astype(np.uint8).tobytes()).hexdigest(),
                         source_start=500,source_end=500+len(values),path="/synthetic/train.txt"),
              validation=dict(bytes=len(validation),sha256="3"*64,source_start=600500,source_end=605500,path="/synthetic/validation.txt"))
    def load(name):return dict(train=values,validation=validation),{**deepcopy(meta),"dataset":name}
    monkeypatch.setattr(stress,"load_data",load)
    return values,validation,meta


@pytest.mark.parametrize("size",stress.SIZES)
def test_subset_metadata_bytes_and_validation_are_preserved(parent_data,size):
    original,validation,meta=parent_data;before=deepcopy(meta)
    arrays,new=stress.load_subset(dict(dataset="war",train_bytes=size))
    np.testing.assert_array_equal(arrays["train"],original[:size])
    assert not np.shares_memory(arrays["train"],original) and arrays["validation"] is validation
    assert new["validation"]==meta["validation"] and meta==before
    assert new["train"]["bytes"]==size and new["train"]["source_end"]==500+size
    assert new["train"]["sha256"]==hashlib.sha256(original[:size].astype(np.uint8).tobytes()).hexdigest()
    assert new["train"]["parent_sha256"]==meta["train"]["sha256"]
    assert new["train"]["parent_bytes"]==len(original) and set(arrays)=={"train","validation"}


@pytest.mark.parametrize("size",[True,0,70000,700000])
def test_unsupported_subset_rejected(parent_data,size):
    with pytest.raises(ValueError):stress.load_subset(dict(dataset="war",train_bytes=size))


@pytest.fixture
def environment(tmp_path,monkeypatch,parent_data):
    primary=tmp_path/"primary";root=tmp_path/"stress";root.mkdir();primary.mkdir()
    monkeypatch.setattr(stress,"PRIMARY_ROOT",primary)
    protocol=tmp_path/"stress.md";protocol.write_text("synthetic secondary protocol")
    monkeypatch.setattr(stress,"PROTOCOL",protocol)
    source=tmp_path/"source.py";source.write_text("# synthetic bound source")
    monkeypatch.setattr(stress,"SOURCES",(str(source),str(protocol)))
    for directory in (primary,root):(directory/"weights.json").write_text('{"synthetic":"weights receipt"}')
    _,validation,meta=parent_data
    old=dict(sources={str(source):file_sha(source)},weights=file_sha(primary/"weights.json"),profiles={},
             corpora={name:dict(manifest_sha256=meta["manifest_sha256"],source_sha256=meta["source_sha256"],
                                split_bytes=dict(train=meta["train"]["bytes"],validation=len(validation))) for name in stress.CORPORA})
    for gpu in (0,1):
        for arch in stress.ARCH:
            relative=f"preflight/{gpu}/{arch}-128.json";path=primary/relative
            path.parent.mkdir(parents=True,exist_ok=True);cp=path.with_suffix(".pt");cp.write_bytes(b"synthetic checkpoint")
            write(path,dict(status="passed",atol=0,gpu=str(gpu),parameters=stress.ge.parameters(arch,128),
                 engine=file_sha(stress.ge.__file__),config=dict(model=dict(width=128,layers=2),metadata=dict(architecture=arch)),
                 checkpoint_sha256=file_sha(cp)))
            old["profiles"][relative]=file_sha(path)
    write(primary/"plan.json",old)
    plan=stress.plan_for(root);write(root/"plan.json",plan)
    return root,plan


def seal(root):
    write(root/"issued.json",dict(synthetic=True));write(root/"prefix-wave.json",dict(codes=[0]*8))
    write(root/"gate.json",dict(plan=file_sha(root/"plan.json"),issued=file_sha(root/"issued.json"),
                               bindings={"prefix-wave.json":file_sha(root/"prefix-wave.json")}))
    return file_sha(root/"gate.json")


def test_plan_and_two_stages_bind_original_profiles_weights_and_subsets(environment):
    root,plan=environment
    assert len(plan["profiles"])==8 and set(plan["corpora"]["war"]["subsets"])=={"65536","524288"}
    assert "path" not in plan["corpora"]["war"]["subsets"]["65536"]
    assert "path" not in plan["corpora"]["war"]["validation"]
    p,prefix=stress.validate(root,"prefix",file_sha(root/"plan.json"))
    q,finish=stress.validate(root,"finish",seal(root))
    assert p==q==plan and prefix==finish and len(sum(finish,[]))==64
    (root/"issued.json").write_text("changed")
    with pytest.raises(ValueError,match="Forecast"):stress.validate(root,"finish",file_sha(root/"gate.json"))


def test_plan_is_unchanged_by_machine_local_data_paths(environment,monkeypatch):
    root,plan=environment;old=stress.load_data
    def moved(name):
        arrays,meta=old(name)
        meta["train"]["path"]="/other/machine/train.txt"
        meta["validation"]["path"]="/other/machine/validation.txt"
        return arrays,meta
    monkeypatch.setattr(stress,"load_data",moved)
    assert stress.plan_for(root)==plan


def test_profile_and_original_weight_drift_rejected(environment):
    root,plan=environment;path=next(iter(plan["profiles"]))
    from pathlib import Path
    Path(path).write_text("changed")
    with pytest.raises((ValueError,KeyError,json.JSONDecodeError)):
        stress.validate(root,"prefix",file_sha(root/"plan.json"))


def test_worker_reuses_original_training_and_subset_cache(environment,monkeypatch):
    root,plan=environment;calls=[]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES","0")
    monkeypatch.setattr(stress.gap_collect,"train",lambda root,row,stage,sha,data,meta:calls.append((row,stage,len(data["train"]),meta)))
    stress.worker(root,"prefix",file_sha(root/"plan.json"),0)
    assert len(calls)==8 and all(row["train_bytes"]==size and stage=="prefix" for row,stage,size,meta in calls)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES","1")
    with pytest.raises(ValueError,match="device"):stress.worker(root,"prefix",file_sha(root/"plan.json"),0)


def test_wave_schema_exclusive_logs_and_failures_preserved(environment,monkeypatch):
    root,plan=environment;launched=[]
    def launch(command,**kw):
        launched.append((command,kw["env"]["CUDA_VISIBLE_DEVICES"]))
        return SimpleNamespace(wait=lambda:0)
    monkeypatch.setattr(stress.subprocess,"Popen",launch)
    stress.wave(root,"prefix",file_sha(root/"plan.json"))
    receipt=json.loads((root/"prefix-wave.json").read_text())
    assert receipt["codes"]==[0]*8 and receipt["devices"]==2 and receipt["seconds"]>=0
    assert [gpu for _,gpu in launched]==["0"]*4+["1"]*4
    assert len(list((root/"logs").glob("prefix-*.log")))==8
    with pytest.raises(ValueError,match="Preserve"):stress.wave(root,"prefix",file_sha(root/"plan.json"))
    def fail(*a,**kw):raise OSError("synthetic launch failure")
    monkeypatch.setattr(stress.subprocess,"Popen",fail)
    with pytest.raises(ValueError,match="failed"):stress.wave(root,"finish",seal(root))
    failed=json.loads((root/"finish-wave.json").read_text())
    assert failed["codes"]==[-1]*8 and len(failed["launch_errors"])==8

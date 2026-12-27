from copy import deepcopy
from itertools import product
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import gap_stress_dense as dense
from scripts.transfer_data import sha256
from tdmodel import gap_engine as ge
from tdmodel.trajectory_collect import file_sha


def write(path, value):
    path.write_text(json.dumps(value))


def fixture(tmp_path, monkeypatch):
    (tmp_path/"dense").mkdir(); (tmp_path/"final").mkdir()
    rows = {}
    for j, (arch, dataset, size) in enumerate(product(("causal_mixer", "ema_ssm"), ("war", "lesmis"), dense.TRAIN_SIZES)):
        for rep in (0, 1):
            for letter in "abcd":
                rid = f"S{j:02d}{rep}{letter}"
                rows[rid] = dict(run_id=rid, architecture=arch, cell=arch, dataset=dataset, width=128,
                                 steps=3200, lr=.001, wd=.075, schedule="cosine", seed=j*2+rep,
                                 train_bytes=size, parameters=ge.parameters(arch,128))
    write(tmp_path/"weights.json", {"synthetic": True}); write(tmp_path/"issued.json", {})
    plan = dict(rows=rows, sources={}, weights=file_sha(tmp_path/"weights.json"),
                corpora={name: dict(manifest_sha256="1"*64, source_sha256="2"*64,
                                    split_bytes=dict(train=1_000_000,validation=300),
                                    subsets={str(size):dict(bytes=size,sha256=sha256(bytes(size))) for size in dense.TRAIN_SIZES},
                                    validation=dict(bytes=300,sha256=sha256(bytes(300)))) for name in ("war","lesmis")})
    write(tmp_path/"plan.json", plan)
    write(tmp_path/"gate.json", dict(plan=file_sha(tmp_path/"plan.json"), issued=file_sha(tmp_path/"issued.json"), dense=file_sha(dense.__file__)))
    fake = SimpleNamespace(validate=lambda root,stage,digest:(plan, []))
    monkeypatch.setattr(dense,"_collector",lambda:fake)
    return plan, file_sha(tmp_path/"gate.json"), fake


def data_for(row):
    data = dict(train=np.zeros(row["train_bytes"],dtype=np.int64),validation=np.zeros(300,dtype=np.int64))
    meta = dict(dataset=row["dataset"],manifest_sha256="1"*64,source_sha256="2"*64,
                **{split:dict(bytes=len(values),sha256=sha256(values.astype(np.uint8).tobytes())) for split,values in data.items()})
    return data,meta


def final(tmp_path,plan,gate):
    rid="S000a";row=plan["rows"][rid];data,meta=data_for(row)
    cp=tmp_path/"final"/(rid+".pt");cp.write_bytes(b"synthetic checkpoint; never deserialize")
    record=dict(row=row,gate=gate,plan=file_sha(tmp_path/"plan.json"),stage="finish",data=meta,
                gpu="0",validation=[2.]*21,train=[1.]*21,checkpoint_sha256=file_sha(cp),
                updates=2560,targets=2560*512)
    write(cp.with_suffix(".json"),record)
    return row,data,meta,record,cp


def test_all_64_rows_partition_and_collector_validation(tmp_path,monkeypatch):
    plan,gate,fake=fixture(tmp_path,monkeypatch);calls=[]
    fake.validate=lambda root,stage,digest:(calls.append((stage,digest)) or plan, [])
    left=dense.contract(tmp_path,0,gate)[1];right=dense.contract(tmp_path,1,gate)[1]
    assert len(left)==len(right)==32 and not set(left)&set(right)
    assert set(left)|set(right)==set(plan["rows"])
    assert calls==[("finish",gate)]*2


@pytest.mark.parametrize("path",["weights.json","issued.json","plan.json","gate.json"])
def test_frozen_bindings_reject_changes(tmp_path,monkeypatch,path):
    _,gate,_=fixture(tmp_path,monkeypatch);(tmp_path/path).write_text('{"changed":true}')
    with pytest.raises((ValueError,KeyError)):dense.contract(tmp_path,0,gate)


def test_rehashed_wrong_code_missing_row_and_helper_drift(tmp_path,monkeypatch):
    plan,gate,_=fixture(tmp_path,monkeypatch)
    monkeypatch.setattr(dense,"REPLAY_HELPER_SHA256","0"*64)
    with pytest.raises(ValueError,match="helper"):dense.contract(tmp_path,0,gate)
    monkeypatch.setattr(dense,"REPLAY_HELPER_SHA256",file_sha(dense.gap_dense.__file__))
    plan["rows"].pop("S000a");write(tmp_path/"plan.json",plan)
    gate_record=json.loads((tmp_path/"gate.json").read_text());gate_record["plan"]=file_sha(tmp_path/"plan.json")
    write(tmp_path/"gate.json",gate_record)
    with pytest.raises(ValueError,match="64"):dense.contract(tmp_path,0,file_sha(tmp_path/"gate.json"))


def test_subset_and_full_validation_provenance(tmp_path,monkeypatch):
    plan,_,_=fixture(tmp_path,monkeypatch);row=plan["rows"]["S000a"];data,meta=data_for(row)
    dense.validate_data(plan,row,data,meta)
    with pytest.raises(ValueError,match="Only train/validation"):
        dense.validate_data(plan,row,{**data,"test":np.zeros(10)},meta)
    with pytest.raises(ValueError,match="Full validation"):
        dense.validate_data(plan,row,{**data,"validation":data["validation"][:-1]},meta)
    with pytest.raises(ValueError,match="subset"):
        dense.validate_data(plan,row,{**data,"train":data["train"][:-1]},meta)
    bad=deepcopy(meta);bad["train"]["sha256"]="0"*64
    with pytest.raises(ValueError,match="subset metadata"):dense.validate_data(plan,row,data,bad)
    with pytest.raises(ValueError,match="int64"):
        dense.validate_data(plan,row,{**data,"train":data["train"].astype(float)},meta)
    portable=deepcopy(meta)
    portable["train"]["path"]="/different-machine/full-train.txt"
    portable["validation"]["path"]="/different-machine/validation.txt"
    dense.validate_data(plan,row,data,portable)
    altered={**data,"validation":data["validation"].copy()};altered["validation"][0]=1
    with pytest.raises(ValueError,match="bytes differ"):
        dense.validate_data(plan,row,altered,meta)


@pytest.mark.parametrize("change",[{"stage":"remaining"},{"gpu":"1"},{"updates":3200},{"targets":1},
                                   {"validation":[True]*21},{"train":[float("nan")]*21},{"status":"failed"}])
def test_final_receipt_requires_finish_work_and_finite_curves(tmp_path,monkeypatch,change):
    plan,gate,_=fixture(tmp_path,monkeypatch);row,data,meta,record,cp=final(tmp_path,plan,gate)
    args=(tmp_path,"S000a",row,gate,file_sha(tmp_path/"plan.json"),meta,0)
    assert dense.bound_final(*args)[0]==record
    write(cp.with_suffix(".json"),{**record,**change})
    with pytest.raises(ValueError):dense.bound_final(*args)


def test_checkpoint_hash_and_exclusive_complete_receipt(tmp_path,monkeypatch):
    plan,gate,_=fixture(tmp_path,monkeypatch);row,data,meta,record,cp=final(tmp_path,plan,gate)
    fake=SimpleNamespace(load=lambda *a,**kw:{},cuda=SimpleNamespace(get_device_name=lambda:"synthetic"),
                         __version__="synthetic",version=SimpleNamespace(cuda=None))
    obj=SimpleNamespace(step=3200,curve=[dict(step=i*160,value=2.) for i in range(21)],
                        config=ge.config(row,device="cpu"),evaluate=lambda split="validation":record[split][-1])
    monkeypatch.setattr(dense,"_torch",lambda:fake)
    monkeypatch.setattr(dense.ge,"engine",lambda *a,**kw:obj)
    monkeypatch.setattr(dense.transfer_dense,"dense_loss",lambda obj:dict(loss=1.9,count=256,chunks=4,
                        validation_bytes=300,excluded_initial_bytes=1,excluded_trailing_bytes=43))
    receipt=dense.audit_one(tmp_path,"S000a",row,gate,plan,data,meta,0)
    assert receipt["primary_exact"] and receipt["validation"]==2 and receipt["train"]==1
    assert receipt["count"]==256 and receipt["data"]["train"]["bytes"]==65536
    assert receipt["dense_helper_sha256"]==file_sha(dense.transfer_dense.__file__)
    with pytest.raises(ValueError,match="preserve"):
        dense.audit_one(tmp_path,"S000a",row,gate,plan,data,meta,0)
    cp.write_bytes(b"changed")
    with pytest.raises(ValueError,match="checkpoint"):
        dense.bound_final(tmp_path,"S000a",row,gate,file_sha(tmp_path/"plan.json"),meta,0)


def test_main_caches_by_both_dataset_and_training_size(tmp_path,monkeypatch):
    plan,gate,fake=fixture(tmp_path,monkeypatch);loads=[];audits=[]
    def load(row):
        loads.append((row["dataset"],row["train_bytes"]))
        return data_for(row)
    fake.load_subset=load
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES","0")
    monkeypatch.setattr(dense,"audit_one",lambda *args:audits.append(args))
    dense.main([str(tmp_path),"0",gate])
    assert len(loads)==len(set(loads))==4 and len(audits)==32
    assert all(len(args[5]["train"])==args[2]["train_bytes"] for args in audits)

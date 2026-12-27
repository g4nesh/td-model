from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import gap_dense as dense
from scripts.gap_collect import design
from tdmodel import gap_engine as ge
from tdmodel.trajectory_collect import file_sha


def write(path, value):
    path.write_text(json.dumps(value))


def fixture(tmp_path):
    (tmp_path/"dense").mkdir();(tmp_path/"final").mkdir()
    panels,rows=design(dict(war=256,lesmis=256))
    info={name:dict(dataset=name,manifest_sha256="1"*64,source_sha256="2"*64,
          train=dict(bytes=256,sha256="3"*64),validation=dict(bytes=300,sha256="4"*64)) for name in ("war","lesmis")}
    plan=dict(panels=panels,rows=rows,sources={},corpora={name:dict(manifest_sha256=meta["manifest_sha256"],
         source_sha256=meta["source_sha256"],split_bytes=dict(train=256,validation=300)) for name,meta in info.items()})
    write(tmp_path/"plan.json",plan)
    write(tmp_path/"gate.json",dict(plan=file_sha(tmp_path/"plan.json"),dense=file_sha(dense.__file__)))
    arrays=dict(train=np.zeros(256,dtype=np.int64),validation=np.zeros(300,dtype=np.int64))
    return plan,info,arrays,file_sha(tmp_path/"gate.json")


def test_all_128_rows_partition_without_dropping(tmp_path):
    plan,_,_,gate=fixture(tmp_path)
    left=dense.contract(tmp_path,0,gate)[1];right=dense.contract(tmp_path,1,gate)[1]
    assert len(left)==len(right)==64 and not set(left)&set(right)
    assert set(left)|set(right)==set(plan["rows"])
    assert all(int(rid[3])==0 for rid in left) and all(int(rid[3])==1 for rid in right)


@pytest.mark.parametrize("field",["plan","dense"])
def test_gate_rejects_changed_binding(tmp_path,field):
    _,_,_,_=fixture(tmp_path);gate=json.loads((tmp_path/"gate.json").read_text());gate[field]="0"*64
    write(tmp_path/"gate.json",gate)
    with pytest.raises(ValueError):dense.contract(tmp_path,0,file_sha(tmp_path/"gate.json"))


def test_missing_run_and_helper_drift_rejected(tmp_path,monkeypatch):
    plan,_,_,gate=fixture(tmp_path)
    monkeypatch.setattr(dense,"HELPER_SHA256","0"*64)
    with pytest.raises(ValueError,match="helper"):dense.contract(tmp_path,0,gate)
    monkeypatch.undo();plan["rows"].pop("G000a");write(tmp_path/"plan.json",plan)
    write(tmp_path/"gate.json",dict(plan=file_sha(tmp_path/"plan.json"),dense=file_sha(dense.__file__)))
    with pytest.raises(ValueError,match="128"):dense.contract(tmp_path,0,file_sha(tmp_path/"gate.json"))


def test_metadata_and_train_length_are_bound(tmp_path):
    plan,info,arrays,_=fixture(tmp_path);row=plan["rows"]["G000a"];meta=info[row["dataset"]]
    dense.validate_data(plan,row,arrays,meta)
    for change in (dict(source_sha256="0"*64),dict(manifest_sha256="0"*64),dict(dataset="other")):
        with pytest.raises(ValueError):dense.validate_data(plan,row,arrays,{**meta,**change})
    with pytest.raises(ValueError):dense.validate_data(plan,row,{**arrays,"test":np.zeros(100)},meta)
    with pytest.raises(ValueError):dense.validate_data(plan,row,{**arrays,"train":arrays["train"][:-1]},meta)


def final_record(tmp_path,plan,info,gate):
    rid="G000a";row=plan["rows"][rid];cp=tmp_path/"final"/(rid+".pt");cp.write_bytes(b"synthetic; never deserialize")
    record=dict(row=row,gate=gate,plan=file_sha(tmp_path/"plan.json"),stage="remaining",data=info[row["dataset"]],
                gpu="0",validation=[2.]*21,train=[1.]*21,checkpoint_sha256=file_sha(cp))
    write(cp.with_suffix(".json"),record)
    return row,record,cp


def test_final_record_exact_bindings_and_checkpoint_hash(tmp_path):
    plan,info,_,gate=fixture(tmp_path);row,record,cp=final_record(tmp_path,plan,info,gate)
    args=(tmp_path,"G000a",row,gate,file_sha(tmp_path/"plan.json"),info[row["dataset"]],0)
    assert dense.bound_final(*args)[0]==record
    for change in (dict(stage="prefix"),dict(gpu="1"),dict(train=[float("nan")]*21),dict(validation=[True]*21),dict(data={})):
        write(cp.with_suffix(".json"),{**record,**change})
        with pytest.raises(ValueError):dense.bound_final(*args)
    write(cp.with_suffix(".json"),record);cp.write_bytes(b"changed")
    with pytest.raises(ValueError,match="checkpoint"):dense.bound_final(*args)


def fake_obj(row,record):
    return SimpleNamespace(step=row["steps"],curve=[dict(step=i*row["steps"]//20,value=2.) for i in range(21)],
                           config=ge.config(row,device="cpu"),evaluate=lambda split="validation":record[split][-1])


def test_both_endpoints_must_replay_exactly(tmp_path):
    plan,info,_,gate=fixture(tmp_path);row,record,_=final_record(tmp_path,plan,info,gate)
    obj=fake_obj(row,record)
    assert dense.replay_endpoints(obj,record,row)==(2.,1.)
    for split in ("train","validation"):
        obj.evaluate=lambda which="validation":record[which][-1]+(1e-12 if which==split else 0.)
        with pytest.raises(ValueError,match="exactly"):dense.replay_endpoints(obj,record,row)
    obj=fake_obj(row,record);obj.step-=1
    with pytest.raises(ValueError,match="terminal"):dense.replay_endpoints(obj,record,row)


def test_receipt_is_exclusive_and_has_required_fields(tmp_path,monkeypatch):
    plan,info,arrays,gate=fixture(tmp_path);row,record,cp=final_record(tmp_path,plan,info,gate)
    fake=SimpleNamespace(load=lambda *a,**kw:{},cuda=SimpleNamespace(get_device_name=lambda:"synthetic-device"),
                         __version__="synthetic",version=SimpleNamespace(cuda=None))
    monkeypatch.setattr(dense,"_torch",lambda:fake)
    monkeypatch.setattr(dense.ge,"engine",lambda *a,**kw:fake_obj(row,record))
    monkeypatch.setattr(dense.transfer_dense,"dense_loss",lambda obj:dict(loss=1.9,count=256,chunks=4,
                        validation_bytes=300,excluded_initial_bytes=1,excluded_trailing_bytes=43))
    receipt=dense.audit_one(tmp_path,"G000a",row,gate,plan,arrays,info[row["dataset"]],0)
    assert receipt["primary_exact"] is True and receipt["validation"]==2. and receipt["train"]==1.
    assert receipt["count"]==256 and receipt["checkpoint_sha256"]==file_sha(cp)
    assert receipt["gate"]==gate and receipt["code"]==file_sha(dense.__file__)
    assert receipt["elapsed_s"]>=receipt["dense_elapsed_s"]>=0
    with pytest.raises(ValueError,match="preserve"):
        dense.audit_one(tmp_path,"G000a",row,gate,plan,arrays,info[row["dataset"]],0)

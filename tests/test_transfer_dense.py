import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import transfer_dense as dense
from tdmodel.trajectory_collect import file_sha


def write(path, value):
    path.write_text(json.dumps(value))


def fixture(tmp_path):
    (tmp_path/"dense").mkdir();(tmp_path/"final").mkdir()
    rows={p+str(i):dict(architecture="causal_mixer",cell="causal_mixer",dataset="prose",steps=6400,
          seed=171000,lr=.001,wd=.075,schedule="flat",run_id=p+str(i)) for p in "ABCD" for i in range(1,7)}
    write(tmp_path/"plan.json",dict(rows=rows))
    write(tmp_path/"gate.json",dict(plan=file_sha(tmp_path/"plan.json")))
    return rows,file_sha(tmp_path/"gate.json")


@pytest.mark.parametrize("length,chunks,tail",[(65,1,0),(128,1,63),(129,2,0),(641,10,0),(650,10,9)])
def test_all_disjoint_full_target_windows(length,chunks,tail):
    starts=list(dense.windows(length))
    targets=[i for start in starts for i in range(start+1,start+65)]
    assert len(starts)==chunks and len(targets)==len(set(targets))==chunks*64
    assert targets==list(range(1,chunks*64+1))
    assert length-1-len(targets)==tail


@pytest.mark.parametrize("length",[64,0,True,65.])
def test_bad_window_length_rejected(length):
    with pytest.raises(ValueError):dense.windows(length)


def test_complete_contract_partition_and_changed_gate(tmp_path):
    rows,gate=fixture(tmp_path)
    a=dense.contract(tmp_path,0,gate)[1];b=dense.contract(tmp_path,1,gate)[1]
    assert len(a)==len(b)==12 and not set(a)&set(b) and set(a)|set(b)==set(rows)
    assert all(r[0] in "AB" for r in a) and all(r[0] in "CD" for r in b)
    with pytest.raises(ValueError,match="Gate"):dense.contract(tmp_path,0,"0"*64)
    rows.pop("A1");write(tmp_path/"plan.json",dict(rows=rows))
    with pytest.raises(ValueError,match="Plan"):dense.contract(tmp_path,0,gate)


def test_reject_missing_planned_run_even_if_rehashed(tmp_path):
    rows,gate=fixture(tmp_path);rows.pop("A1")
    write(tmp_path/"plan.json",dict(rows=rows));write(tmp_path/"gate.json",dict(plan=file_sha(tmp_path/"plan.json")))
    with pytest.raises(ValueError,match="24"):dense.contract(tmp_path,0,file_sha(tmp_path/"gate.json"))


def test_final_hash_row_gate_and_finite_loss_bindings(tmp_path):
    rows,gate=fixture(tmp_path);cp=tmp_path/"final"/"A1.pt";cp.write_bytes(b"synthetic checkpoint bytes; never loaded")
    record=dict(row=rows["A1"],gate=gate,loss=[1.]*21,checkpoint_sha256=file_sha(cp))
    path=cp.with_suffix(".json");write(path,record)
    assert dense.bound_final(tmp_path,"A1",rows["A1"],gate)[0]==record
    for changed in ({**record,"gate":"0"*64},{**record,"loss":[1.]*20},
                    {**record,"loss":[float("nan")]*21},{**record,"loss":[True]*21}):
        write(path,changed)
        with pytest.raises(ValueError):dense.bound_final(tmp_path,"A1",rows["A1"],gate)
    write(path,record);cp.write_bytes(b"changed")
    with pytest.raises(ValueError,match="checkpoint"):dense.bound_final(tmp_path,"A1",rows["A1"],gate)


def fake_engine(torch,n=650):
    class Uniform(torch.nn.Module):
        def forward(self,x):
            # Deterministic varied confidence exercises the last short batch's weighting.
            out=torch.zeros((*x.shape,256));out[...,0]=x.float()/32
            return out
    obj=SimpleNamespace(config={"model":{"context_length":64}},data={"validation":np.arange(n)%256},model=Uniform())
    def batch(split,starts):
        assert split=="validation"
        return (torch.tensor(np.stack([obj.data[split][s:s+64] for s in starts])),
                torch.tensor(np.stack([obj.data[split][s+1:s+65] for s in starts])))
    obj._batch=batch
    return obj


def test_dense_token_weighting_mode_rng_and_no_test_access():
    torch=pytest.importorskip("torch");obj=fake_engine(torch);before=torch.get_rng_state().clone()
    result=dense.dense_loss(obj)
    x,y=obj._batch("validation",list(dense.windows(650)))
    expected=float(torch.nn.functional.cross_entropy(obj.model(x).reshape(-1,256),y.reshape(-1),reduction="none").double().mean())
    assert result["loss"]==pytest.approx(expected,abs=1e-12)
    assert result["count"]==640 and result["chunks"]==10 and result["excluded_trailing_bytes"]==9
    assert obj.model.training and torch.equal(before,torch.get_rng_state())
    obj.model.eval();dense.dense_loss(obj);assert not obj.model.training


def test_dense_nonfinite_failure_restores_mode():
    torch=pytest.importorskip("torch");obj=fake_engine(torch)
    obj.model.forward=lambda x:torch.full((*x.shape,256),math.nan)
    with pytest.raises(ValueError,match="Nonfinite"):dense.dense_loss(obj)
    assert obj.model.training


def test_existing_receipt_rejected_before_checkpoint_loading(tmp_path):
    rows,gate=fixture(tmp_path);(tmp_path/"dense"/"A1.json").write_text("preserved")
    with pytest.raises(ValueError,match="already exists"):
        dense.audit_one(tmp_path,"A1",rows["A1"],gate,"0"*64,{}, {},0)
    assert (tmp_path/"dense"/"A1.json").read_text()=="preserved"

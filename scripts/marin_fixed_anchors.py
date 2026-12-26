"""Compare zero, one, or three shared calibration runs on the same disjoint groups."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.marin_extrapolation import METHODS, CONTROLS, digest, require, sha
from scripts.marin_transfer_checks import BUDGETS, DRAWS, SEED, donors, evaluate_draws


def choose(groups, ids):
    require(len(set(groups))>3 and len(set(ids))==len(groups)==len(ids), "Missing independent runs")
    # The selection function sees identifiers only. Do not search seeds for a better panel.
    order = sorted(set(groups), key=lambda g:digest(["fixed-calibration",str(g)]))[:3]
    labels = np.array(groups)
    chosen = [min(np.flatnonzero(labels==g),key=lambda i:digest(["fixed-run",str(ids[i])])) for g in order]
    return np.array(chosen), np.flatnonzero(~np.isin(labels,order))


def fit_offsets(forecast, measured):
    forecast, measured = np.asarray(forecast,float), np.asarray(measured,float)
    require(measured.ndim==2 and measured.shape==forecast.shape and len(measured)>0 and
            measured.shape[1]==5 and np.isfinite([forecast,measured]).all(), "Expected aligned five-point donors")
    return (measured-forecast).mean(axis=0)


def run(folder, out):
    hashes = json.loads((folder/"hashes.json").read_text())
    require(all(sha(folder/k)==v for k,v in hashes.items()), "Corrupt calibration inputs")
    rows = np.load(folder/"calibration.npz",allow_pickle=False)
    y, labels, ids = rows["truth"], rows["group_ids"], rows["run_ids"]
    chosen, held = choose(labels, ids)
    test_groups = labels[held]
    previous = json.loads((folder/"summary.json").read_text())["calibration"]["scores"]
    selected = rows["sampled_run_indices"]
    require(np.array_equal(selected,donors(labels,DRAWS,max(BUDGETS),SEED)) and
            (labels[selected]!=labels[None,:,None]).all(), "Donor indices changed")
    require((np.diff(np.sort(np.unique(labels,return_inverse=True)[1][selected],axis=-1),axis=-1)>0).all(),
            "Duplicate donor group")
    methods = list(METHODS) + ["archived_"+c for c in CONTROLS]
    detail, result = {}, {}
    for name in methods+["donor_mean"]:
        uncorrected = np.zeros_like(y) if name=="donor_mean" else rows[name+"_0"]
        for k in BUDGETS:
            reconstructed = uncorrected[None,:,:]+(y-uncorrected)[selected[:,:,:k]].mean(axis=2)
            require(np.allclose(reconstructed,rows[f"{name}_{k}"],rtol=0,atol=1e-12), "Draw mismatch")
            require(evaluate_draws(reconstructed,y,labels)==previous[str(k)][name],"Metric mismatch")
        for k in (0,1,3):
            if k==0 and name=="donor_mean":
                continue
            ix = chosen[:k]
            offset = fit_offsets(uncorrected[ix],y[ix]) if k else np.zeros(5)
            forecast = uncorrected[held]+offset
            hits = abs(np.expm1(forecast-y[held]))<=.05
            r = evaluate_draws(forecast[None,:,:],y[held],test_groups)
            result.setdefault(k,{})[name] = dict(r, endpoint_hits=int(hits[:,-1].sum()),
                all_hits=int(hits.all(axis=1).sum()),applied_offsets=offset.tolist())
            detail.setdefault(k,{})[name] = forecast.tolist()
    doc = {"selection":"First three SHA256-ranked group IDs, one SHA256-ranked run ID from each. "
                       "Exclude all three groups from every comparison. No draw search.",
           "anchors":ids[chosen].tolist(),"excluded_siblings":len(ids)-len(held)-len(chosen),
           "target_runs":len(held),"target_groups":len(set(test_groups)), "target_ids":ids[held].tolist(),
           "source_sha256":sha(__file__), "input_hashes":hashes, "scores":result,
           "replayed_random_draws":DRAWS,"scope":"Retrospective. Original evaluation outcomes were already exposed. "
           "A transferred offset requires the same forecast method and comparable evaluation fractions."}
    out.mkdir()
    for name, obj in (("fixed.json",doc),("predictions.json",detail)):
        with (out/name).open("x") as f:
            json.dump(obj,f,indent=2,sort_keys=True,allow_nan=False)
            f.write("\n")
    print(len(held),len(set(test_groups)))
    for k,v in result.items():
        for name in ("archived_progress_prefix","archived_progress_config","size_token_scaling","donor_mean"):
            if name in v:
                print(k,name,*[round(v[name][key],5) for key in ("endpoint_mae","five_query_mae","endpoint_hits","all_hits")])


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("out",type=Path)
    a=parser.parse_args()
    run(a.folder,a.out)

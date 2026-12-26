"""Retrospective size-shift selection and same-size calibration diagnostics for Marin."""
import argparse
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path
import time

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from scripts.marin_extrapolation import (
    Extrapolator, METHODS, ROOT, load_cohorts, load_split, require, score, sha, write_json,
)

SEED = 20261226
DRAWS = 256
BUDGETS = (1, 3, 6, 12)


def inner_split(cases):
    """Simulate the next increase in scale entirely inside the archived training partition."""
    require(all(c.partition == "train" for c in cases), "Unexpected held labels")
    def size(case):
        return dict(case.config_features)["model.parameter_count"]
    sizes = sorted(set(map(size, cases)))
    require(len(sizes) == 3, "Expected three training scales")
    val = [c for c in cases if size(c) == sizes[-1]]
    exclude = {c.group_id for c in val}
    train = [c for c in cases if c.group_id not in exclude]
    require(set(map(size, train)) == set(sizes[:-1]), "Lost training scale")
    return train, val


def validate_shift(cases, out):
    train, val = inner_split(cases)
    rows = {}
    attempts = {}
    for name in METHODS:
        start = time.monotonic()
        attempts[name] = {"status":"started"}
        write_json(out/"attempts.json", attempts)
        try:
            model = Extrapolator(name).fit(train)
            pred = model.predict([replace(c, truth=()) for c in val])
            joblib.dump(model, out/(name+".joblib"))
            write_json(out/(name+".json"), {"fit":model.parameters(), "predictions":pred})
            rows[name] = score(val, pred)
        except Exception as exc:
            attempts[name] = {"status":"failed","elapsed":time.monotonic()-start,"error":str(exc)}
            write_json(out/"attempts.json", attempts)
            raise
        attempts[name] = {"status":"completed","elapsed":time.monotonic()-start}
        write_json(out/"attempts.json", attempts)
    return {"training":len(train), "validation":len(val), "excluded":len(cases)-len(train)-len(val),
            "selection":min(METHODS, key=lambda n:(rows[n]["endpoint_mae"],n)), "scores":rows}


def donors(groups, draws, budget, seed):
    """Sample groups uniformly, then one full run per selected group. Exclude target siblings."""
    bucket = defaultdict(list)
    for i,g in enumerate(groups):
        bucket[g].append(i)
    require(len(bucket)>budget>0 and draws>0, "Insufficient independent groups")
    rng = np.random.default_rng(seed)
    result = np.empty((draws, len(groups), budget), dtype=int)
    for g, targets in sorted(bucket.items()):
        possible = [bucket[k] for k in sorted(bucket) if k != g]
        order = rng.random((draws,len(possible))).argsort(axis=1)[:,:budget]
        samples = np.array([rng.choice(indices,draws) for indices in possible])
        result[:,targets,:] = samples[order,np.arange(draws)[:,None]][:,None,:]
    return result


def evaluate_draws(pred, truth, groups):
    error = pred - truth[None,:,:]
    require(error.shape[1:] == (len(groups),5) and np.isfinite(error).all(), "Invalid error panel")
    labels = np.array(groups)
    w = np.array([1./(labels==g).sum() for g in groups])
    w /= w.sum()
    hits = abs(np.expm1(error)) <= .05
    end = abs(error[:,:, -1]) @ w
    return {"endpoint_mae":float(end.mean()), "five_query_mae":float((abs(error).mean(axis=2)@w).mean()),
            "endpoint_signed_bias":float((error[:,:,-1]@w).mean()),
            "endpoint_within_5pct_group_rate":float((hits[:,:,-1]@w).mean()),
            "all_five_within_5pct_group_rate":float((hits.all(2)@w).mean()),
            "endpoint_within_5pct_run_rate":float(hits[:,:,-1].mean()),
            "all_five_within_5pct_run_rate":float(hits.all(2).mean())}


def calibrate(cases, source, out):
    path = source/"size/predictions.jsonl"
    inventory = json.loads((source/"size/artifact-manifest.json").read_text())["files"]
    require({p["path"]:p["sha256"] for p in inventory}[path.name]==sha(path), "Predictions changed")
    test = sorted(cases, key=lambda c:c.run_id)
    groups = [c.group_id for c in test]
    y = np.array([c.truth for c in test])
    table = defaultdict(dict)
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row["partition"] == "test":
            table[row["method"]][row["run_id"]] = row["prediction"]
    require(len(table)==8 and len(test)==38 and len(set(groups))==23, "Unexpected test population")
    picks = donors(groups, DRAWS, max(BUDGETS), SEED)
    outputs = {"sampled_run_indices":picks, "truth":y, "run_ids":np.array([c.run_id for c in test]),
               "group_ids":np.array(groups), "query_steps":np.array([c.query_steps for c in test])}
    results = {0:{}}
    for k in BUDGETS:
        avg = y[picks[:,:,:k]].mean(axis=2)
        outputs[f"donor_mean_{k}"] = avg
        results[k] = {"donor_mean":evaluate_draws(avg,y,groups)}
    for name, rows in table.items():
        pred = np.array([rows[c.run_id] for c in test])
        outputs[name+"_0"] = pred
        results[0][name] = evaluate_draws(pred[None,:,:],y,groups)
        for k in BUDGETS:
            corrected = pred[None,:,:] + (y-pred)[picks[:,:,:k]].mean(axis=2)
            outputs[f"{name}_{k}"] = corrected
            results[k][name] = evaluate_draws(corrected,y,groups)
    np.savez_compressed(out/"calibration.npz",**outputs)
    return {"source_sha256":sha(path),"seed":SEED,"draws":DRAWS,"runs":len(test),"groups":len(set(groups)),
            "query_alignment":"same ordinal evaluation query, approximate fractional progress",
            "design":"For each target group, sample k other groups without replacement, one completed run each. "
                     "Average their signed truth minus prediction at each query. Compare against mean donor truths. "
                     "Donors differ across targets. These are expectations over random draws, not a single deployment set.",
            "scores":results}


def run(source, out):
    started = time.monotonic()
    data = ROOT/"data/consortium-v2/records.jsonl"
    digest = sha(data)
    cases, _, meta = load_split(ROOT/"runs/forecasting-size-20261226",load_cohorts(data)["ncpl-marin"],digest)
    out.mkdir()
    with threadpool_limits(limits=2):
        inner = validate_shift(cases["train"], out)
    write_json(out/"inner-selection.json",inner)
    calibration = calibrate(cases["test"],source,out)
    summary = {"inner_validation":inner,"calibration":calibration,"source_sha256":sha(__file__),
               "base_script_sha256":sha(ROOT/"scripts/marin_extrapolation.py"),
               "records_sha256":digest,"manifest_sha256":meta["input_hashes"]["manifest.json"],
               "scope":"Exploratory retrospective diagnostic designed after seeing test summaries. "
                       "Only k=0 excludes all target-size outcomes. Each positive k spends k full same-size runs.",
               "device":"CPU","elapsed_seconds":time.monotonic()-started}
    write_json(out/"summary.json",summary)
    write_json(out/"hashes.json",{p.name:sha(p) for p in sorted(out.iterdir())})
    print(inner["selection"], summary["elapsed_seconds"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    run(args.source,args.output)

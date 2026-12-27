"""Exploratory schedule model after seeing prefix saturation, before reading suffixes.

Separate a slower training clock from the potential benefit of lowering the
instantaneous LR. The historical matched pairs estimate only the latter.
"""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from tdmodel.horizon_collect import now
from tdmodel.horizon_metrics import read, check
from tdmodel.simulation_forecast import PLAN, rank
from tdmodel.trajectory_collect import file_sha, write_json

ISSUED = "4ca16c887997c92461245409eecc9b5d54567a41111f3965f95369e6805f5466"
POWERS = (0., .5, 1.)
EXPONENT = .4


def clock(h, schedule, power):
    """Clock at the 21 checkpoints, plus the instantaneous fraction of peak LR."""
    check(schedule in ("flat","cosine") and h%20==0 and h>=20, "Bad recipe")
    t = np.arange(1,h+1)/h
    rate = np.where(t<=.05,t/.05,1. if schedule=="flat" else .55+.45*np.cos(np.pi*(t-.05)/.95))
    index = np.arange(h//20-1,h,h//20)
    return np.r_[0.,np.cumsum(rate**power)[index]], np.r_[0.,rate[index]]


def fit(history):
    pairs = defaultdict(dict)
    for path, sha in history.items():
        check(file_sha(path)==sha, "Changed training curve")
        row = read(path)
        key = (row["architecture"],row["steps"],row["lr"],row["seed"])
        check(row["schedule"] not in pairs[key], "Duplicate donor")
        pairs[key][row["schedule"]] = row["loss"]
    check(len(pairs)==56 and all(set(p)=={"flat","cosine"} for p in pairs.values()), "Wrong donor pairs")
    fitted = {}
    for power in POWERS:
        rates, coefficients = [], []
        for (_,h,lr,_), values in sorted(pairs.items()):
            flat,_ = clock(h,"flat",power)
            cosine,relative = clock(h,"cosine",power)
            # Correct for the initial gap at 20% before measuring late LR effects.
            diff = np.interp(cosine,flat,values["flat"])-values["cosine"]
            effect = (diff[12:]-diff[4])/(relative[4]-relative[12:])
            rates.append(lr)
            coefficients.append(float(np.median(effect)))
        # Robust log-LR regression via pairwise slopes and median intercept.
        x = np.log(np.asarray(rates)/.001)
        slope = float(np.median([(a-b)/(i-j) for i,a in zip(x,coefficients)
                                 for j,b in zip(x,coefficients) if i>j]))
        fitted[str(power)] = dict(slope=slope,intercept=float(np.median(coefficients-slope*x)))
    return fitted


def project(fitted, lr, schedule, steps, loss):
    check(len(loss)==5 and np.isfinite(loss).all() and min(loss)>=0 and lr>0,"Prefix only")
    predictions = {}
    for power in POWERS:
        coef = fitted[str(power)]
        scale = coef["intercept"]+coef["slope"]*np.log(lr/.001)
        t, rate = clock(steps,schedule,power)
        for corrected in (True,False):
            if not corrected and power!=0.:
                continue
            effect = scale*(rate[4]-rate) if corrected else np.zeros_like(rate)
            # Remove the estimated annealing effect from the measured speed.
            visible = np.asarray(loss)+effect[:5]
            x = (t[2:]/t[4])**(-EXPONENT)-1.
            amplitude = max(0.,float(np.dot(x[:2],visible[2:4]-visible[4])/np.dot(x[:2],x[:2])))
            curve = loss[-1]+amplitude*x[3:]-effect[5:]
            method = {0.:"speed_decay",.5:"speed_sqrt",1.:"speed_area"}[power] if corrected else "speed_only"
            predictions[method] = np.maximum(curve,0.).tolist()
    return predictions


def generate(root):
    check(file_sha(root/"issued.json")==ISSUED and file_sha(root/"plan.json")==PLAN, "Wrong prefixes")
    issued = read(root/"issued.json")
    check(file_sha(root/"gain.json")==issued["gain"],"Historical binding")
    model = fit(read(root/"gain.json")["historical_sha256"])
    forecasts = defaultdict(dict)
    for rid,x in issued["inputs"].items():
        for method,curve in project(model,**x).items():
            forecasts[method][rid] = curve
    lists = {m:rank(issued["panels"],v) for m,v in forecasts.items()}
    # Check whether schedule diversity or schedule alone explains a selection.
    for schedule in ("flat","cosine"):
        subset = {p:[i for i in ids if issued["inputs"][i]["schedule"]==schedule]
                  for p,ids in issued["panels"].items()}
        lists["current_"+schedule] = rank(subset,issued["forecasts"]["persistence"])
    return dict(status="Exploratory after seeing the prefixes and locked forecasts. Separate from primary study.",
                primary_exploratory="speed_sqrt", input_sha256=ISSUED, code=file_sha(__file__), matched_pairs=56,
                fitted=model, exponent=EXPONENT, forecasts=dict(forecasts),shortlists=lists)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    r = parser.parse_args().root
    write_json(r/"clock.json",dict(generate(r),created=now()))

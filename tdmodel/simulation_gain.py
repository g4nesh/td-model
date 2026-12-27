"""Fixed joint forecasts of remaining NLL improvement from one 20% prefix.

Training rows contain complete 1,600/3,200-step historical curves on the common
21-point fractional grid. Prediction uses five losses only and jointly returns
the sixteen 25%-100% losses. Architecture is provenance, never a feature.

The primary ridge adds six explicit speed/shape features to initial/current
loss, relative progress, log LR, schedule and log duration. The no-speed control
omits intermediate losses and all explicit speed features; initial-to-current
progress remains available. Both use the same rows, targets, alpha and 0.85
shrinkage toward the training-average gain. Five-neighbor retrieval (including
all exact boundary ties) uses only same-schedule historical rows. Nothing is
refitted or calibrated at prediction.
This extrapolation from two observed durations is exploratory, not a validated
simulation of longer training or an architecture-general accuracy guarantee.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math

import numpy as np


METHODS = ("gain_ridge", "gain_ridge_no_speed", "gain_neighbors")
BASE_NAMES = ("log_lr", "cosine", "log_steps", "initial_loss", "cutoff_loss", "relative_prefix_drop")
SPEED_NAMES = ("speed_0_5pct_per_1000", "speed_5_10pct_per_1000", "speed_10_15pct_per_1000",
               "speed_15_20pct_per_1000", "last_speed_change_per_1000", "recent_share_of_prefix_drop")
ALPHA = 16.
SHRINKAGE = .85
FEATURE_CLIP = 3.
NEIGHBORS = 5
DISTANCE_FLOOR = .25
OBSERVATION_FRACTION = .2
QUERY_FRACTIONS = [i/20 for i in range(5,21)]
SOURCE_STEPS = (1600,3200)


def _require(ok,message):
    if not ok:
        raise ValueError(message)


def _number(value):
    return type(value) in (int,float) and math.isfinite(value)


def _loss(values,size):
    _require(isinstance(values,list) and len(values) == size
             and all(_number(v) and v >= 0 for v in values),f"Expected {size} finite nonnegative losses")


def _recipe(lr,schedule,steps):
    _require(_number(lr) and lr > 0,"Invalid learning rate")
    _require(schedule in ("flat","cosine"),"Unsupported schedule")
    _require(type(steps) is int and steps >= 20 and steps % 20 == 0,"steps must be a positive multiple of 20")


def _features(lr,schedule,steps,loss):
    _recipe(lr,schedule,steps);_loss(loss,5)
    values=np.asarray(loss,dtype=float)
    progress=loss[0]-loss[-1]
    base=[math.log(lr),float(schedule == "cosine"),math.log(steps),loss[0],loss[-1],
          progress/max(loss[0],.05)]
    speed=(values[:-1]-values[1:])*(1000/(.05*steps))
    shape=np.r_[speed,speed[-1]-speed[-2],(loss[-2]-loss[-1])/max(abs(progress),.05)]
    shape=np.sign(shape)*np.log1p(abs(shape))
    result=np.r_[base,shape]
    _require(np.isfinite(result).all(),"Nonfinite derived prefix feature")
    return result


def _normalize(x,spec):
    return np.clip((x-spec["mean"])/spec["scale"],-FEATURE_CLIP,FEATURE_CLIP)*spec["active"]


def _ridge(x,y):
    center=x.mean(0);target=y.mean(0)
    centered=x-center
    coef=np.linalg.solve(centered.T@centered+ALPHA*np.eye(x.shape[1]),centered.T@(y-target))
    _require(np.isfinite(coef).all(),"Nonfinite fitted coefficient")
    return dict(center=center.tolist(),coef=coef.tolist(),intercept=target.tolist())


def fit(rows):
    """Fit shared remaining-gain models on supplied historical rows only."""
    _require(isinstance(rows,list) and len(rows) >= 4,"At least four historical rows are required")
    for row in rows:
        _require(isinstance(row,dict) and set(row) == {"architecture","lr","schedule","steps","loss"},"Unexpected historical row fields")
        _require(row["architecture"] in ("gru","lstm","tcn"),"Unsupported historical architecture")
        _recipe(row["lr"],row["schedule"],row["steps"]);_loss(row["loss"],21)
        _require(row["steps"] in SOURCE_STEPS,"Training supports historical 1600/3200-step curves only")
    _require({r["schedule"] for r in rows} == {"flat","cosine"},"Both historical schedules are required")
    _require({r["steps"] for r in rows} == set(SOURCE_STEPS),"Both historical durations are required")
    # Sort by admissible inputs first. Outcome ordering only resolves rows with
    # identical observable inputs; neighbor selection includes all distance ties.
    # Architecture never affects numerical row order or tie-breaking.
    ordered=sorted(rows,key=lambda r:(json.dumps({"lr":r["lr"],"schedule":r["schedule"],"steps":r["steps"],
        "loss":r["loss"][:5]},sort_keys=True,separators=(",",":")),tuple(r["loss"][5:])))
    x=np.asarray([_features(r["lr"],r["schedule"],r["steps"],r["loss"][:5]) for r in ordered])
    y=np.asarray([r["loss"][4]-np.asarray(r["loss"][5:],dtype=float) for r in ordered])
    mean,scale=x.mean(0),x.std(0)
    active=scale >= 1e-10;scale=np.where(active,scale,1.)
    _require(np.isfinite(mean).all() and np.isfinite(scale).all() and np.isfinite(y).all(),"Nonfinite historical transform")
    normalization=dict(mean=mean.tolist(),scale=scale.tolist(),active=active.tolist())
    z=_normalize(x,normalization)
    ridge={"gain_ridge":_ridge(z,y),"gain_ridge_no_speed":_ridge(z[:,:len(BASE_NAMES)],y)}
    # Equal total squared-distance weight for base information and speed/shape.
    weights=np.zeros(z.shape[1])
    groups=[np.flatnonzero(active[:len(BASE_NAMES)]),np.flatnonzero(active[len(BASE_NAMES):])+len(BASE_NAMES)]
    present=sum(bool(len(group)) for group in groups)
    for group in groups:
        if len(group):weights[group]=1/math.sqrt(present*len(group))
    canonical=sorted(rows,key=lambda r:json.dumps(r,sort_keys=True,separators=(",",":")))
    digest=hashlib.sha256(json.dumps(canonical,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
    return {"schema_version":1,"primary":"gain_ridge","methods":list(METHODS),
        "observation_fraction":OBSERVATION_FRACTION,"query_fractions":QUERY_FRACTIONS,
        "feature_names":list(BASE_NAMES+SPEED_NAMES),"base_feature_count":len(BASE_NAMES),
        "normalization":normalization,"ridge":ridge,
        "neighbors":{"embedding":(z*weights).tolist(),"weights":weights.tolist(),"gain":y.tolist(),
                     "schedule":[r["schedule"] for r in ordered]},
        "mean_gain":y.mean(0).tolist(),"training_rows":len(rows),"training_sha256":digest,
        "training_horizons":list(SOURCE_STEPS),"training_lr_support":[min(r["lr"] for r in rows),max(r["lr"] for r in rows)],
        "provenance_architecture_counts":dict(sorted(Counter(r["architecture"] for r in rows).items())),
        "hyperparameters":{"ridge_alpha":ALPHA,"shrinkage":SHRINKAGE,"standardized_feature_clip":FEATURE_CLIP,
            "neighbors":NEIGHBORS,"neighbor_distance_floor":DISTANCE_FLOOR,"constant_threshold":1e-10,
            "speed_transform":"signed_log1p of NLL decrease per 1000 optimizer updates; signed_log1p of recent prefix-drop share",
            "neighbor_distance":"equal block weight for admitted base and speed features; same schedule only; include all exact fifth-neighbor distance ties",
            "prediction_floor":0.},
        "information":{"target":"cutoff NLL minus each future NLL, jointly at the sixteen fixed future fractions",
            "features":"known peak LR, schedule, declared horizon and five visible validation losses only",
            "ablation":"no-speed omits intermediate losses and all explicit derivatives/shape features; initial-to-cutoff progress remains",
            "shrinkage":"0.85 of each fitted gain deviation from the historical mean gain",
            "architecture":"validated and summarized as provenance only; not a feature, retrieval filter or tie-breaker",
            "limits":"historical rows may be dependent; no held-out performance, uncertainty calibration or long-horizon transfer is claimed"}}


def predict(model,lr,schedule,steps,loss):
    """Forecast one run from exactly five visible losses; never fit on inputs."""
    _require(isinstance(model,dict) and model.get("schema_version") == 1,"Unsupported fitted bundle")
    _require(model.get("methods") == list(METHODS) and model.get("feature_names") == list(BASE_NAMES+SPEED_NAMES)
             and model.get("base_feature_count") == len(BASE_NAMES),"Fitted feature/method schema differs")
    x=_features(lr,schedule,steps,loss);z=_normalize(x,model["normalization"])
    _require(z.shape == (len(BASE_NAMES)+len(SPEED_NAMES),) and np.isfinite(z).all(),"Invalid fitted normalization")
    mean=np.asarray(model["mean_gain"],dtype=float)
    _require(mean.shape == (16,) and np.isfinite(mean).all(),"Invalid historical mean gain")
    gains={}
    for method in METHODS[:2]:
        spec=model["ridge"][method]
        features=z if method == "gain_ridge" else z[:len(BASE_NAMES)]
        raw=(features-spec["center"])@np.asarray(spec["coef"])+spec["intercept"]
        gains[method]=mean+SHRINKAGE*(raw-mean)
    neighbor=model["neighbors"]
    embedding=z*np.asarray(neighbor["weights"])
    distance=np.linalg.norm(np.asarray(neighbor["embedding"])-embedding,axis=1)
    eligible=[i for i,s in enumerate(neighbor["schedule"]) if s == schedule]
    _require(eligible,"No historical analogs for the supplied schedule")
    ordered=sorted(eligible,key=lambda i:(distance[i],i))
    boundary=distance[ordered[min(NEIGHBORS,len(ordered))-1]]
    chosen=[i for i in ordered if distance[i] <= boundary]
    weights=1/(distance[chosen]+DISTANCE_FLOOR);weights/=weights.sum()
    raw=weights@np.asarray(neighbor["gain"])[chosen]
    gains["gain_neighbors"]=mean+SHRINKAGE*(raw-mean)
    result={method:np.maximum(loss[-1]-gains[method],0.).tolist() for method in METHODS}
    _require(all(len(v) == 16 and all(_number(p) and p >= 0 for p in v) for v in result.values()),"Invalid derived forecast")
    return result

"""Offline 20% forecast from a byte-LM prefix. No training files, state or network.

    python -m scripts.simulate_prefix INPUT.json [--output FORECAST.json]
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from scripts.simulation_clock import project
from scripts.simulation_results import CLOCK
from scripts import simulation_clock
from tdmodel.horizon_metrics import read, check
from tdmodel.simulation_forecast import bound, pins, PLAN, forecast
from tdmodel.trajectory_collect import file_sha, write_json

REPORT = Path("reports/sim-transfer-2026-12-27")


def simulate(x):
    check(isinstance(x,dict) and set(x)=={"steps","lr","schedule","loss"},
          "Supply only steps, lr, schedule and loss")
    check(type(x["steps"]) is int and x["steps"]>=20 and x["steps"]%20==0,
          "Use a total budget divisible by 20")
    check(type(x["lr"]) in (int,float) and .00031<=x["lr"]<=.00265,"Outside supported peak LR range")
    check(isinstance(x["loss"],list) and len(x["loss"])==5 and
          all(type(v) in (float,int) and math.isfinite(v) and v>=0 for v in x["loss"]),
          "Five nonnegative finite losses required at 0/5/10/15/20 percent")
    check(x["schedule"] in ("flat","cosine"),"Unknown schedule")
    gain = read(REPORT/"gain.json")
    check(gain["plan"]==PLAN and gain["sources"]==pins()
          and file_sha(REPORT/"gain.json")=="fd27ef0eaed00fd47136c28cfbf5ae1ebe52b08e75bc7ab6735ab9a189bc665b"
          and file_sha(REPORT/"clock.json")==CLOCK
          and file_sha(simulation_clock.__file__)==read(REPORT/"clock.json")["code"],"Forecast bundle drift")
    predictions,info = forecast(*bound(REPORT),gain["model"],**x)
    speed = project(read(REPORT/"clock.json")["fitted"],**x)
    predictions.update(speed)
    predictions["blend_half"] = np.mean([predictions["adaptive"],predictions["speed_area"]],axis=0).tolist()
    active = ("adaptive","prefix_power","gain_ridge","gain_ridge_no_speed","speed_area","blend_half")
    return dict(
        inputs=x,cutoff=x["steps"]//5,query_steps=[i*x["steps"]//20 for i in range(5,21)],
        trajectory_nll={m:predictions[m] for m in active},
        endpoint={m:dict(loss=predictions[m][-1],ppl=math.exp(predictions[m][-1]) if predictions[m][-1]<709 else None,
                         remaining_gain=x["loss"][-1]-predictions[m][-1]) for m in active},
        alignment=info,alignment_at_limit=abs(info["shift_eighths"])==info["limit_eighths"],
        advisory="Experimental byte-LM validation forecasts. The half blend was selected post hoc. "
                 "Do not use these values as calibrated probabilities or as an automatic pruning rule.",
        version=dict(plan=PLAN,clock=CLOCK,script=file_sha(__file__)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    result=simulate(read(args.input))
    if args.output:
        write_json(args.output,result)
    else:
        print(json.dumps(result,indent=2,allow_nan=False))

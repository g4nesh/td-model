"""Post-hoc cross-architecture diagnostics. No result here is a fresh test."""
import argparse
from pathlib import Path

import numpy as np

from tdmodel.horizon_metrics import read, check
from tdmodel.simulation_forecast import rank
from tdmodel.simulation_metrics import evaluate
from tdmodel.trajectory_collect import file_sha, write_json


def predict_one(prefix, forecasts, source):
    """The target supplies only cutoff loss, schedule and already issued predictions."""
    check(set(prefix)=={"loss","schedule"} and len(prefix["loss"])==5, "Prefix only")
    check(set(forecasts)=={"adaptive","speed_area"} and all(len(x)==16 for x in forecasts.values()),
          "Expected two aligned curves")
    check({s["schedule"] for s in source}=={"flat","cosine"},"Both schedules required")
    # Fit the average error at each future fraction without using the target labels.
    def bias(rows):
        return np.mean([np.subtract(s["truth"],s["adaptive"]) for s in rows],axis=0)
    same = [s for s in source if s["schedule"]==prefix["schedule"]]
    mean_change = np.mean([np.subtract(s["truth"],s["cutoff"]) for s in same],axis=0)
    adaptive = np.asarray(forecasts["adaptive"])
    methods = dict(
        adaptive_global=adaptive+bias(source),
        adaptive_schedule=adaptive+bias(same),
        schedule_mean=prefix["loss"][-1]+mean_change,
        blend_half=(adaptive+forecasts["speed_area"])/2)
    return {k:np.maximum(v,0.).tolist() for k,v in methods.items()}


def replay(data):
    panels, runs, original = (data[k] for k in ("panels","runs","predictions"))
    truth = {k:v["loss"][5:] for k,v in runs.items()}
    results = {}
    for split in ("other_architecture","other_architecture_6400"):
        predictions, donors = {}, {}
        for name,ids in panels.items():
            architecture = {runs[k]["architecture"] for k in ids}
            check(len(architecture)==1, "Mixed target panel")
            donor_ids = sorted(k for k,x in runs.items() if x["architecture"] not in architecture
                               and (split=="other_architecture" or x["steps"]==6400))
            check(not set(donor_ids).intersection(ids),"Target leakage")
            donors[name] = donor_ids
            history = [dict(truth=truth[k],adaptive=original["adaptive"][k],
                            schedule=runs[k]["schedule"],cutoff=runs[k]["loss"][4]) for k in donor_ids]
            for k in ids:
                prefix = dict(loss=runs[k]["loss"][:5],schedule=runs[k]["schedule"])
                single = predict_one(prefix,{m:original[m][k] for m in ("adaptive","speed_area")},history)
                for m,values in single.items():
                    predictions.setdefault(m,{})[k]=values
        choices = {m:rank(panels,p) for m,p in predictions.items()}
        metrics = evaluate(panels,truth,predictions,choices)
        results[split] = dict(sources=donors,predictions=predictions,shortlists=choices,
            scores={m:dict(**v["aggregate"]["macro_complete_support"],**metrics["policies"][m]["macro"])
                    for m,v in metrics["methods"].items()},
            by_panel={p:{m:dict(**v["per_panel"][p]["metrics"],**metrics["policies"][m]["per_panel"][p])
                         for m,v in metrics["methods"].items()} for p in panels})
    return results


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report",type=Path)
    report=parser.parse_args().report
    path=report/"replay-data.json"
    write_json(report/"recalibration.json",dict(
        status="Post hoc. Designed after inspecting schedule bias. No fresh evidence or retuning of the primary.",
        input_sha256=file_sha(path),source_sha256=file_sha(__file__),
        notes="Both directions pool the same four panels. The half blend requires no donor rows. The schedule mean control uses no adaptive forecast.",
        results=replay(read(path))))

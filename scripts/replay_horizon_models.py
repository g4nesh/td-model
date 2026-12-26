"""Reconstruct all locked predictions from the small standalone model and prefix records."""
from pathlib import Path
import argparse
import json
import numpy as np
from tdmodel.forecast_run import predict, INPUT
from tdmodel.trajectory_collect import file_sha


def replay(root):
    read = lambda path: json.loads(path.read_text())
    parameters = read(root/"predictor.json")
    truth = root/"forecasts"/"predictions.jsonl"
    lock = read(root/"forecasts"/"lock.json")
    if file_sha(truth) != lock["predictions.jsonl"]:
        raise ValueError("Changed predictions")
    records = [json.loads(line) for line in truth.read_text().splitlines()]
    expected = {(o["run_id"],o["method"]):o["prediction"] for o in records}
    if len(records) != len(expected):
        raise ValueError("Duplicate forecasts")
    largest, scalar_count = 0., 0
    for row in read(root/"plan.json"):
        rid = row["run_id"]
        x = read(root/"prefix"/f"{rid}.json")
        context = {k:x[k] for k in INPUT}
        scalar = predict(parameters,context)["trajectories"]
        all_methods = predict(parameters,{**context,"state":x["state"]})["trajectories"]
        for key, values in all_methods.items():
            reference = expected.pop((rid,key))
            largest = max(largest, float(np.max(abs(np.array(reference)-values))))
            np.testing.assert_allclose(values,reference,rtol=0,atol=1e-9)
        for key, values in scalar.items():
            np.testing.assert_allclose(values,all_methods[key],rtol=0,atol=1e-9)
        scalar_count += len(scalar)
    if expected:
        raise ValueError("Missing forecasts")
    return {"run_prefixes_replayed": len(records)//len(all_methods),
            "scalar_only_runs_times_methods": scalar_count,
            "runs_times_methods": len(records), "largest_absolute_prediction_error": largest,
            "model_sha256":file_sha(root/"predictor.json"), "original_lock_sha256":file_sha(root/"forecasts"/"lock.json")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    print(json.dumps(replay(parser.parse_args().root),indent=2))

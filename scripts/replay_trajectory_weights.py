"""Replay fitted CUDA predictors with each held suffix stripped before inference."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from tdmodel import trajectory_forecast as tf
from tdmodel.trajectory_audit import check_study, read_lines
from tdmodel.trajectory_collect import file_sha, write_json
from tdmodel.trajectory_panel import require


def context(row):
    return {**{k: row[k] for k in tf.PLAN_FIELDS}, "prefix": row["prefix"], "state": row["state"]}


def replay(root, name, transfer):
    folder = root / name
    checked = check_study(root, folder, transfer)
    rows = {r["run_id"]: json.loads((root / "inputs" / (r["run_id"] + ".json")).read_text())
            for r in json.loads((root / "plan.json").read_text())}
    keys = tuple(sorted(next(iter(rows.values()))["state"]))
    expected = {(r["run_id"], r["method"], r["seed"]): r for r in read_lines(folder / "individual-predictions.jsonl")
                if r["method"] != "lookup"}
    fits, forecasts, max_error = 0, 0, 0.
    for fit in read_lines(folder / "fit-provenance.jsonl"):
        if fit["status"] != "completed":
            continue
        train = [rows[i] for i in fit["train_run_ids"]]
        held = [context(rows[i]) for i in fit["test_run_ids"]]
        method, seed = fit["method"], fit["seed"]
        model_path = folder / fit["weights"]
        require(file_sha(model_path) == fit["weights_sha256"], "Unverified weights")
        saved = tf.torch.load(model_path, map_location="cpu", weights_only=True)
        require(saved["method"] == method and saved["seed"] == seed and saved["epochs"] == tf.EPOCHS,
                "Wrong fit binding")
        y = np.array([r["future"] for r in train])
        scaler = tf.fit_feature_transform(train, keys, method)
        scaler.update(target_mean=float(y.mean()), target_scale=max(float(y.std()), 1e-6))
        require(scaler == saved["transform"], "Scaling differs from training-only reconstruction")
        tf.deterministic(seed)
        model = tf.TrajectoryNet(saved["input_dimensions"], method).to("cuda")
        model.load_state_dict(saved["state_dict"])
        model.eval()
        batches = [(method, held)]
        if method == "progress_full":
            batches.append(("progress_swap", tf.swapped_state(held)[0]))
        for label, batch in batches:
            p, clock, gates = tf.predict(model, scaler, batch, "cuda")
            for j, row in enumerate(batch):
                receipt = expected.pop((row["run_id"], label, seed))
                require("future" not in row, "Held label in replay")
                for actual, key in ((p[j], "prediction"), (clock[j], "coordinate"), (gates[j], "warp_weights")):
                    np.testing.assert_allclose(actual, receipt[key], rtol=0, atol=1e-6)
                max_error = max(max_error, float(np.max(abs(p[j]-receipt["prediction"]))))
                forecasts += 1
        fits += 1
    require(not expected and fits == checked["verified_fit_receipts"], "Incomplete replay")
    return dict(verified_models=fits, individual_forecasts=forecasts, max_abs_prediction_error=max_error,
                training_only_scalers_equal=True, held_future_supplied_to_inference=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    start = time.perf_counter()
    tf.torch.set_num_threads(1)
    result = {name: replay(root, name, mode) for name, mode in
              (("forecast", None), ("transfer-200-to-400", "steps"), ("transfer-flat-to-cosine", "schedule"))}
    result.update(device=tf.torch.cuda.get_device_name(0), elapsed_s=time.perf_counter()-start,
                  source_sha256=file_sha(__file__), forecast_tolerance=1e-6)
    write_json(root / "replay-verification.json", result)
    print(json.dumps(result, indent=2))

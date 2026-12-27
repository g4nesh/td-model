"""Verify the complete transferred reversal pilot before producing replay results.

From the repository root, run
    python -m scripts.reversal_audit runs/reversal-2026-12-27 reports/reversal-2026-12-27

Checks the hashes of checkpoint bytes without deserializing them. Exact CUDA
replay is attested by the separately bound dense-worker receipts. The local
audit does not rerun CUDA or fit predictive models.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import math
from pathlib import Path
import re

from scripts import gap_qwen, reversal_collect as collector, reversal_dense, reversal_score
from tdmodel.horizon_metrics import check, number, read
from tdmodel.trajectory_collect import file_sha, write_json


def stamp(t):
    value = datetime.fromisoformat(t)
    check(value.utcoffset() is not None, "Timestamp missing timezone")
    return value


def inventory(root, manifest):
    """Permit only regular files under the specified study. Never open a path from the manifest."""
    check(root.is_dir() and not root.is_symlink(), "Invalid study root")
    paths = {}
    for path in root.rglob("*"):
        check(not path.is_symlink() and (path.is_dir() or path.is_file()), f"Unsafe entry {path}")
        if path.is_file():
            paths[path.relative_to(root).as_posix()] = path
    files = {}
    prefix = f"runs/{root.name}/"
    for line in manifest.read_text().splitlines():
        match = re.fullmatch(r"([a-f0-9]{64}) [ *](.+)", line)
        check(match and match[2].startswith(prefix), "Malformed or out-of-study manifest line")
        name = match[2][len(prefix):]
        check(name in paths and name not in files, f"Missing or repeated file {name}")
        check(file_sha(paths[name]) == match[1], f"File hash mismatch {name}")
        files[name] = match[1]
    check(files and paths.keys() == files.keys(), "Empty or incomplete file manifest")
    return files


def _coverage(files, directory, names):
    observed = {path for path in files if path.startswith(directory+"/")}
    expected = {directory+"/"+name for name in names}
    check(observed == expected, f"{directory} coverage mismatch {sorted(expected ^ observed)[:5]}")


def _elapsed(record, start="created", duration="elapsed_s"):
    left, right = stamp(record[start]), stamp(record["completed"])
    t = record[duration]
    check(left < right and number(t) and t > 0 and abs((right-left).total_seconds()-t) < .1,
          "Inconsistent elapsed time")
    return left, right


def _row(rec, row, stage, corpus, files):
    pre = stage == "prefix"
    rid, n = row["run_id"], 4 if pre else 20
    path = ("prefix" if pre else "final")+"/"+rid+".pt"
    check(rec["row"] == row and rec["stage"] == stage and rec["plan"] == files["plan.json"]
          and rec["gate"] == (None if pre else files["gate.json"]) and rec["gpu"] == rid[3]
          and rec["checkpoint_sha256"] == files[path] and rec.get("status", "completed") == "completed",
          f"{stage} identity or checkpoint mismatch {rid}")
    check(type(rec["updates"]) is int and rec["updates"]*5 == row["steps"]*(1 if pre else 4)
          and type(rec["targets"]) is int and rec["targets"] == 512*rec["updates"], f"Training budget {rid}")
    check(number(rec["train_eval_s"]) and 0 < rec["train_eval_s"] <= rec["elapsed_s"], f"Train time {rid}")
    data = rec["data"]
    check(data["dataset"] == row["dataset"] and data["unit"] == "byte"
          and data["manifest_sha256"] == corpus["manifest_sha256"] and data["source_sha256"] == corpus["source_sha256"]
          and collector.subset_binding(data["train"]) == corpus["subsets"][str(row["train_bytes"])]
          and collector.subset_binding(data["validation"]) == corpus["validation"], f"Data drift {rid}")
    for field in ("validation", "train"):
        curve = rec[field]
        check(isinstance(curve, list) and len(curve) == n+1 and all(number(x) and x >= 0 for x in curve),
              f"{field} curve {rid}")
    check(len(rec["telemetry"]) == n, f"Telemetry length {rid}")
    for j, item in enumerate(rec["telemetry"], 1):
        lr = row["lr"]*(.1 + .45*(1+math.cos(math.pi*(j-1)/19)))
        check(item.keys() == {"gradient_norm", "learning_rate", "train_loss", "weight_norm", "step"}
              and all(number(v) and v >= 0 for v in item.values()) and item["step"] == j*row["steps"]//20
              and math.isclose(item["learning_rate"], lr, rel_tol=1e-10), f"Telemetry or schedule drift {rid}")
    return _elapsed(rec)


def _resume(prefix, final):
    check(prefix["parent_sha256"] is None and final["parent_sha256"] == prefix["checkpoint_sha256"]
          and final["row"] == prefix["row"] and final["data"] == prefix["data"]
          and all(final[k][:len(prefix[k])] == prefix[k] for k in ("train", "validation", "telemetry")),
          "Resume lineage or prefix mismatch")


def _log(path, expected):
    """Match ordered progress events to their corresponding execution intervals."""
    rows = [line.split() for line in path.read_text().splitlines() if line.strip()]
    check(len(rows) == len(expected), f"Log coverage {path}")
    previous = None
    for (timestamp, *event), (left, right, message) in zip(rows, expected):
        t = stamp(timestamp)
        check(event == message and left <= t and (right is None or t <= right)
              and (previous is None or previous <= t), f"Log order, timestamp or step mismatch {path}")
        previous = t


def _wave(root, plan, files, stage):
    pre = stage == "prefix"
    directory = "prefix" if pre else "final"
    digest = files["plan.json" if pre else "gate.json"]
    _coverage(files, directory, [rid+ext for rid in plan["rows"] for ext in (".json", ".pt")])
    wave = read(root/(stage+"-wave.json"))
    work = collector.allocation(plan)
    check(wave["devices"] == 2 and wave["stage"] == stage and wave["digest"] == digest
          and wave["codes"] == [0]*len(work) and not wave.get("launch_errors")
          and wave["work"] == work, f"Worker failures or allocation mismatch {stage}")
    start, end = _elapsed(wave, duration="seconds")
    result = {}
    for index, batch in enumerate(work):
        previous, log = start, []
        for rid in batch:
            row = plan["rows"][rid]
            rec = read(root/directory/(rid+".json"))
            left, right = _row(rec, row, stage, plan["corpora"][row["dataset"]], files)
            check(rid not in result and previous <= left < right <= end, f"Worker timeline {rid}")
            for j in ([1] if pre else range(2, 6)):
                log.append((left, right, [stage, rid, str(j*row["steps"]//5)]))
            result[rid], previous = rec, right
        _log(root/"logs"/f"{stage}-{index}.log", log)
    check(result.keys() == plan["rows"].keys(), f"Incomplete wave {stage}")
    return wave, result


def _dense_row(d, final, files, size, env):
    row = final["row"]
    rid = row["run_id"]
    check(d["row"] == row and d["run_id"] == rid and d["data"] == final["data"]
          and d["gate"] == files["gate.json"] and d["plan"] == files["plan.json"]
          and d["final_sha256"] == files["final/"+rid+".json"]
          and d["checkpoint_sha256"] == final["checkpoint_sha256"]
          and d["code"] == file_sha(reversal_dense.__file__)
          and d["dense_helper_sha256"] == reversal_dense.DENSE_HELPER_SHA256
          and d["replay_helper_sha256"] == reversal_dense.REPLAY_HELPER_SHA256
          and d["gpu"] == rid[3] and d["worker"] == int(rid[3])
          and all(d[k] == env[k] for k in ("device", "torch", "cuda")), f"Dense bindings {rid}")
    check(d["status"] == "completed" and d["primary_exact"] is True and d["primary_targets"] == 8192
          and d["validation"] == final["validation"][-1] and d["train"] == final["train"][-1]
          and d["split"] == "validation" and d["unit"] == "nats/byte" and d["validation_bytes"] == size
          and d["context_length"] == 64 and d["batch_size"] == 8
          and d["count"] == d["chunks"]*64 == (size-1)//64*64
          and d["excluded_initial_bytes"] == 1 and d["excluded_trailing_bytes"] == (size-1)%64
          and number(d["loss"]) and d["loss"] >= 0 and number(d["dense_elapsed_s"])
          and 0 < d["dense_elapsed_s"] <= d["elapsed_s"], f"Dense endpoint or target coverage {rid}")
    return _elapsed(d, start="started")


def _dense(root, plan, files, final, finished, env):
    _coverage(files, "dense", [rid+".json" for rid in final])
    dense = {}
    for gpu in ("0", "1"):
        previous, log = finished, []
        for rid in sorted(i for i in final if i[3] == gpu):
            d = read(root/"dense"/(rid+".json"))
            size = plan["corpora"][plan["rows"][rid]["dataset"]]["split_bytes"]["validation"]
            left, right = _dense_row(d, final[rid], files, size, env[gpu])
            check(previous <= left, f"Dense stage out of order {rid}")
            if log:
                log[-1][1] = left
            log.append([right, None, [rid, "reversal", "dense", "validation", "complete"]])
            dense[rid], previous = d, right
        _log(root/"logs"/f"dense-{gpu}.log", log)
    return dense


def _preflight(root, plan, files, start):
    env, tests, elapsed = {}, {}, []
    expected = {name.removeprefix("preflight/") for name in plan["profiles"]}
    _coverage(files, "preflight", expected | {name.removesuffix(".json")+".pt" for name in expected})
    for name in plan["profiles"]:
        rec = read(root/name)
        check(stamp(rec["finished"]) < start and number(rec["elapsed_s"]) and rec["elapsed_s"] > 0,
              "Preflight duration or order")
        elapsed.append(rec["elapsed_s"])
        runtime = {k: rec[k] for k in ("device", "python", "torch", "cuda")}
        check(env.setdefault(rec["gpu"], runtime) == runtime, "Runtime changed between profiles")
    devices = (root/"logs/devices.log").read_text().splitlines()[1:]
    check(len(devices) == 2 and env.keys() == {"0", "1"}, "GPU count")
    for gpu in env:
        check(devices[int(gpu)].split(",")[0] == env[gpu]["device"], "GPU type")
        env[gpu]["driver"] = devices[int(gpu)].split(",")[-1].strip()
        first = (root/"logs"/f"rcuda-{gpu}.log").read_text()
        retry = (root/"logs"/f"rprofile-{gpu}.log").read_text()
        check(first.count("No such file or directory: 'configs/branch_smoke.json'") == 2
              and re.fullmatch(r"2 failed, 41 passed in [0-9.]+s", first.strip().splitlines()[-1])
              and re.fullmatch(r"63 passed in [0-9.]+s", retry.strip().splitlines()[-1]), "Unexpected CUDA tests")
        tests[gpu] = dict(initial=first.strip().splitlines()[-1], cause="Missing configs/branch_smoke.json",
                          retry=retry.strip().splitlines()[-1])
    return env, tests, math.fsum(elapsed)


def _vote(record, query, code):
    probs = record["option_p"]
    check(record["query"] == query and record["model"] == gap_qwen.MODEL and record["revision"] == gap_qwen.REV
          and record["code"] == code, "Qwen query or model drift")
    check(len(probs) == 4 and all(number(x) and 0 <= x <= 1 for x in probs)
          and abs(sum(probs)-1) < 1e-5 and record["response"] == "ABCD"[probs.index(max(probs))]
          and number(record["letter_mass"]) and 0 <= record["letter_mass"] <= 1+1e-5, "Malformed Qwen probabilities")
    check(type(record["input_tokens"]) is int and record["input_tokens"] > 0
          and type(record["output_tokens"]) is int and record["output_tokens"] == 1
          and number(record["gpu_s"]) and record["gpu_s"] > 0, "Invalid Qwen usage")
    return stamp(record["created"])


def _usage(records):
    return {key: sum(r[key] for r in records) for key in ("gpu_s", "input_tokens", "output_tokens")}


def _queries(root, files, plan, gate, issued, runtime):
    from scripts import reversal_gate
    weights = read(root/"weights.json")
    matched = [line.split() for line in (root/"logs/weights.log").read_text().splitlines()]
    check(weights["model"] == gap_qwen.MODEL and weights["revision"] == gap_qwen.REV
          and len(matched) == len(weights["sha256"]) and dict(matched) == weights["sha256"], "Weight log drift")
    _coverage(files, "qwen", [p+".json" for p in plan["panels"]] + ["env0.json", "env1.json"])
    scores, usage, times, warmups, loads, versions = {}, {}, [], [], [], {}
    code = plan["sources"]["scripts/gap_qwen.py"]
    start, end = stamp(issued["issued"]), stamp(gate["created"])
    for gpu in ("0", "1"):
        env = read(root/"qwen"/f"env{gpu}.json")
        check(env["gpu"] == gpu and env["revision"] == gap_qwen.REV and env["torch"] == runtime[gpu]["torch"]
              and env["transformers"] and number(env["seconds"]) and env["seconds"] > 0, "Qwen runtime")
        versions[gpu] = env["transformers"]
        loads.append(env["seconds"])
        warmups.append(env["warmup"])
        previous = _vote(env["warmup"], dict(prompt="Reply A, B, C or D with one letter."), code)
        check(start < previous < end, "Qwen warmup time")
        panels = sorted(p for p in plan["panels"] if p[-1] == gpu)
        log = (root/"logs"/f"qwen-{gpu}.log").read_text()
        check(re.findall(r"^(R[0-9]{3}) complete$", log, re.M) == panels, "Qwen log coverage")
        for panel in panels:
            data = read(root/"qwen"/(panel+".json"))
            records = data["records"]
            check(data["issued"] == files["issued.json"] and data["device"] == int(gpu) and len(records) == 4,
                  "Qwen source or order coverage")
            for j, r in enumerate(records):
                t = _vote(r, gap_qwen.prompt(issued, panel, "raw", j), code)
                check(previous < t < end, f"Qwen timing {panel}")
                previous = t
                times.append(t)
            scores.update(reversal_gate.decode(issued, panel, records))
            usage[panel] = _usage(records)
    check(len(set(versions.values())) == 1, "Different Qwen runtimes on the two GPUs")
    check(usage == gate["usage"] and scores == gate["scores"] and gate["rankings"] == reversal_gate.rank(issued, scores),
          "Qwen or fused ranking drift")
    return dict(count=len(times), earliest=min(times).isoformat(), latest=max(times).isoformat(),
                model=gap_qwen.MODEL, revision=gap_qwen.REV, transformers=versions["0"], load_seconds=sum(loads),
                warmup=_usage(warmups), usage=_usage(usage.values()))


def _decision(plan, gate, issued, prefix, files):
    from scripts import reversal_gate
    from tdmodel.gap_forecast import INPUT_KEYS
    check(gate["issued"] == files["issued.json"] and gate["plan"] == files["plan.json"] == issued["plan"]
          and gate["predictions"] == issued["predictions"] and issued["panels"] == plan["panels"]
          and issued["fit"] == files["fitted.json"] and issued["weights"] == files["weights.json"],
          "Decision lineage changed")
    receipts = {f"prefix/{rid}.json": files[f"prefix/{rid}.json"] for rid in prefix}
    others = ["fitted.json", "prefix-wave.json", "qwen/env0.json", "qwen/env1.json", "logs/weights.log",
              *[f"qwen/{p}.json" for p in plan["panels"]]]
    check(issued["prefix"] == receipts and gate["bindings"] == {**receipts, **{p: files[p] for p in others}},
          "Decision inputs incomplete or changed")
    inputs = {i: dict(train=rec["train"], validation=rec["validation"],
                      **{k: rec["row"][k] for k in INPUT_KEYS-{"train", "validation"}}) for i, rec in prefix.items()}
    check(inputs == issued["inputs"], "Issued observations do not match prefix")
    context = {}
    for p, ids in plan["panels"].items():
        row = plan["rows"][ids[0]]
        context[p] = dict(dataset=reversal_gate.TITLES[row["dataset"]], architecture=reversal_gate.ARCH[row["architecture"]],
                          **{k: row[k] for k in ("steps", "train_bytes", "parameters")})
        check(len({(inputs[i]["validation"][0], inputs[i]["train"][0]) for i in ids}) == 1, "Unpaired initialization")
    check(context == issued["context"], "Incorrect Qwen context")
    check(all(number(issued["cpu"][k]) and issued["cpu"][k] > 0 for k in ("reversal_suite_s", "gap_suite_s")),
          "Invalid prediction time")


def _compute(waves, prefix, final, dense, queries, cpu, profile_seconds, rankings):
    pre = sum(r["updates"] for r in prefix.values())
    post = sum(r["updates"] for r in final.values())
    full = pre + post
    wall = sum(w["seconds"] for w in waves.values())
    actual = dict(updates=full, targets=full*512, prefix_targets=pre*512, continuation_targets=post*512,
                  training_wave_wall_s=wall, training_wave_gpu_s=2*wall,
                  dense_receipt_gpu_s=math.fsum(d["elapsed_s"] for d in dense.values()),
                  dense_targets=sum(d["count"] for d in dense.values()),
                  preflight_receipt_gpu_s=profile_seconds, qwen=queries, numeric_cpu_s=cpu)
    replay = {}
    for k in (1, 2):
        completed = {sum(final[i]["updates"] for order in ranks.values() for i in order[:k])
                     for ranks in rankings.values()}
        check(len(completed) == 1 and completed.pop()*4 == k*post, "Mismatched policy compute")
        updates = pre + k*post//4
        replay[f"k{k}"] = dict(prefix_runs=len(prefix), completed_runs=k*len(final)//4, updates=updates,
                                targets=512*updates, fraction_of_exhaustive=updates/full,
                                qwen_or_fusion=dict(queries["usage"], calls=queries["count"]),
                                standalone_numeric=dict(input_tokens=0, output_tokens=0, gpu_s=0, calls=0))
    return dict(actual=actual, replay=replay,
                accounting="Training waves span two GPUs, each shared by four workers. Their wall time includes startup, "
                "evaluation and checkpointing. Summing concurrent worker durations would overcount resources. "
                "Dense and preflight times sum individual receipt intervals on serial workers per GPU. "
                "Qwen usage excludes separately reported loading and warmup. Each fusion reuses the same votes. "
                "CPU times cover whole suites. These components exclude provisioning, setup, retries, idle gaps and "
                "historical model development. They are not a bill. Replayed budgets count training targets only. "
                "All suffixes were actually executed.")


def verify(root, report):
    """Return all three derived documents only if the entire transfer passes."""
    manifest = report/"pod-files.sha256"
    files = inventory(root, manifest)
    plan, gate, issued = (read(root/name) for name in ("plan.json", "gate.json", "issued.json"))
    check(plan == collector.plan_for(root), "Study plan, inputs or code changed")
    for name, digest in files.items():
        if (report/name).is_file():
            check(file_sha(report/name) == digest, f"Report mirror differs {name}")
    profiles = len(plan["profiles"])
    checkpoints = sum(p.endswith(".pt") for p in files)
    check(checkpoints == 2*len(plan["rows"])+profiles, "Checkpoint count")
    before, prefix = _wave(root, plan, files, "prefix")
    env, tests, profile_s = _preflight(root, plan, files, stamp(before["created"]))
    _decision(plan, gate, issued, prefix, files)
    check(stamp(before["completed"]) < stamp(issued["issued"]) < stamp(gate["created"]), "Invalid seal order")
    queries = _queries(root, files, plan, gate, issued, env)
    after, final = _wave(root, plan, files, "finish")
    check(stamp(gate["created"]) < stamp(after["created"]), "Continuation before freeze")
    for rid in final:
        _resume(prefix[rid], final[rid])
    dense = _dense(root, plan, files, final, stamp(after["completed"]), env)
    trajectories = {i: dict(validation=r["validation"], train=r["train"], dense=dense[i]["loss"])
                    for i, r in final.items()}
    scores = reversal_score.score(plan, gate, trajectories)
    waves = dict(prefix=before, finish=after)
    compute = _compute(waves, prefix, final, dense, queries, issued["cpu"], profile_s, gate["rankings"])
    audit = dict(status="passed", manifest_sha256=file_sha(manifest), pod_files=len(files),
                 plan=files["plan.json"], gate=files["gate.json"], issued_sha256=files["issued.json"],
                 fitted_sha256=files["fitted.json"], issued=issued["issued"], sealed=gate["created"],
                 workers=16, waves=waves, cuda_tests=tests, runtime=env, compute=compute, profiles=profiles,
                 checkpoints=checkpoints, completed=len(final), dense_exact=len(dense), failed_training_workers=0,
                 policies=len(gate["rankings"]), exclusions=[],
                 scope="Local hashes, collection receipts, prefix forecasts as issued, Qwen responses, rankings and "
                       "replay. CUDA endpoint equality is recorded by the dense workers. No local GPU or model refit.")
    return {"audit.json": audit, "trajectories.json": trajectories, "scores.json": scores}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args(argv)
    results = verify(args.root, args.report)
    for name, value in results.items():
        path = args.report/name
        check(not path.exists() or read(path) == value, f"Preserve prior output {path}")
    for name, value in results.items():
        path = args.report/name
        if not path.exists():
            write_json(path, value)
    audit = results["audit.json"]
    print(f"Verified {audit['pod_files']} files, {audit['completed']} runs and {audit['dense_exact']} dense replays.")


if __name__ == "__main__":
    main()

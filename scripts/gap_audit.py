"""Fail closed on incomplete collection, post-hoc recommendation changes or replay drift."""
from datetime import datetime
from math import cos, pi, isfinite, isclose
from pathlib import Path

from scripts import gap_collect, gap_dense
from scripts.gap_gate import PLAN, seal
from scripts.gap_qwen import MODEL, REV
from scripts.gap_data import expected_manifest
from scripts.gap_dense import HELPER_SHA256
from tdmodel.horizon_metrics import read, check
from tdmodel.trajectory_collect import file_sha
from tdmodel.transfer_cost import allocation

GATE = "c73197ccb539fe0fbfdf762225a780a4691f7a58bc8ce6d686ecb33e102c6d60"


def stamp(iso):
    d = datetime.fromisoformat(iso)
    check(d.utcoffset() is not None, "Timezone missing")
    return d


def inventory(root, report):
    files = {}
    paths = {str(p): p for p in root.rglob("*") if p.is_file()}
    check(not any(p.is_symlink() for p in root.rglob("*")), "Unexpected symlink")
    for line in (report/"pod-files.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        check(name in paths and paths[name] not in files, "Missing or repeated file")
        path = paths[name]
        check(file_sha(path) == digest, "File mismatch "+name)
        files[path] = digest
    check(len(paths) == len(files), "Unverified file")
    for path in [*root.glob("*.json"), *(root/"qwen").glob("*.json")]:
        if path.name.endswith("-wave.json") and path.name != "prefix-wave.json":
            continue
        check(files[path] == file_sha(report/path.relative_to(root)), "Different report file "+path.name)
    return files


def verify_decisions(root, *, reuse=False):
    gate = read(root/"gate.json")
    if reuse:
        from scripts.gap_supported import seal as repeat
        check(file_sha(root/"gate.json") == "d7bccc33e342f220a0046757e9776d44a119aa5845bb6b417faa8fc22f93fe72",
              "Secondary gate changed")
        reproduced = repeat(root, file_sha(root/"plan.json"))
    else:
        check(file_sha(root/"gate.json") == GATE, "Main gate changed")
        reproduced = seal(root)
    check({**reproduced, "created": gate["created"]} == gate, "Seal mismatch")
    issued = read(root/"issued.json")
    plan = read(root/"plan.json")
    wave = read(root/"prefix-wave.json")
    corpora = {s:{k:v for k,v in d.items() if k not in ("subsets", "validation")} for s,d in plan["corpora"].items()}
    check(corpora == {r["dataset"]:r for r in read(root/"corpora.json")["datasets"]}, "Corpus mismatch")
    check(stamp(wave["completed"]) < stamp(issued["issued"]) < stamp(gate["created"]), "Issue order")
    check(len(gate["rankings"]) == (115 if reuse else 120) and len(issued["forecasts"]) == (22 if reuse else 23), "Policy coverage")
    times = []
    for p in plan["panels"]:
        for rec in read(root/"qwen"/(p+".json"))["records"]:
            t = stamp(rec["created"])
            check(stamp(issued["issued"]) < t < stamp(gate["created"]) and rec["model"] == MODEL
                  and rec["revision"] == REV, "Model source or query time")
            times.append(t)
    check(len(times) == (224 if reuse else 448), "Query coverage")
    for j in range(2):
        env = read(root/"qwen"/f"env{j}.json")
        check(env["gpu"] == str(j) and env["revision"] == REV and
              stamp(issued["issued"]) < stamp(env["warmup"]["created"]) < min(
                  stamp(r["created"]) for p in plan["panels"] if p[-1] == str(j)
                  for r in read(root/"qwen"/(p+".json"))["records"]), "Environment drift")
    return gate, issued, plan, dict(earliest=min(times).isoformat(), latest=max(times).isoformat(), count=len(times))


def verify_row(rec, row, stage, wave, checkpoint, plan_sha=PLAN, gate_sha=GATE, subset=None):
    pre = stage == "prefix"
    n = 4 if pre else 20
    check(rec["row"] == row and rec["plan"] == plan_sha and rec["stage"] == stage
          and rec["gate"] == (None if pre else gate_sha) and rec["gpu"] == row["run_id"][3], "Run binding")
    check(rec["checkpoint_sha256"] == checkpoint and rec["targets"] == rec["updates"]*512 and
          rec["updates"]*5 == row["steps"]*(1 if pre else 4), "Checkpoint or budget mismatch")
    check(0 < rec["train_eval_s"] <= rec["elapsed_s"] and stamp(wave["created"]) <= stamp(rec["created"])
          < stamp(rec["completed"]) <= stamp(wave["completed"]), "Time mismatch")
    for field in ("train", "validation"):
        check(len(rec[field]) == n+1 and all(isfinite(x) and x >= 0 for x in rec[field]), "Loss grid")
    check(len(rec["telemetry"]) == n, "Missing telemetry")
    for j, item in enumerate(rec["telemetry"], 1):
        factor = 1 if row["schedule"] == "flat" else .1+.45*(1+cos(pi*(j-1)/19))
        check(item["step"] == j*row["steps"]//20 and all(isfinite(v) for v in item.values())
              and isclose(item["learning_rate"], factor*row["lr"], rel_tol=1e-10), "Wrong schedule")
    data = rec["data"]
    spec = expected_manifest(row["dataset"])
    for key in ("train", "validation"):
        expected = subset if key == "train" and subset is not None else spec["files"][key+".txt"]
        check({k:v for k,v in data[key].items() if k != "path"} == expected, "Split drift")


def warmups(panels, prefix):
    pairs = []
    for ids in panels.values():
        for rate in sorted({prefix[i]["row"]["lr"] for i in ids}):
            a, b = [i for i in ids if prefix[i]["row"]["lr"] == rate]
            x, y = prefix[a], prefix[b]
            check(x["validation"][:2] == y["validation"][:2] and x["train"][:2] == y["train"][:2]
                  and x["telemetry"][0] == y["telemetry"][0], "Warmup drift")
            pairs.append([a,b])
    return pairs


def verify_resume(a, b):
    check(a["parent_sha256"] is None and b["parent_sha256"] == a["checkpoint_sha256"] and a["data"] == b["data"]
          and a["row"] == b["row"] and all(b[k][:len(a[k])] == a[k] for k in ("train","validation","telemetry")),
          "Resume drift")


def verified(root, report):
    files = inventory(root, report)
    reuse = root.name == "gap-reuse-2026-12-27"
    if reuse:
        from scripts import gap_stress_collect as collector, gap_stress_dense as replay
        plan_sha, gate_sha = (file_sha(report/f) for f in ("plan.json", "gate.json"))
        check(read(root/"plan.json") == collector.plan_for(root), "Stress design drift")
        checkpoints, profiles = 128, 0
    else:
        collector, replay = gap_collect, gap_dense
        plan_sha, gate_sha = PLAN, GATE
        checkpoints, profiles = 264, 8
    gate, issued, plan, timing = verify_decisions(root, reuse=reuse)
    check(sum(p.suffix == ".pt" for p in files) == checkpoints, "Checkpoint count")
    for name in plan["profiles"]:
        if reuse:
            check(file_sha(name) == plan["profiles"][name], "Changed original profile")
            continue
        record = read(root/name)
        check(files[(root/name).with_suffix(".pt")] == record["checkpoint_sha256"]
              and stamp(record["finished"]) < stamp(read(root/"prefix-wave.json")["created"]), "Profile drift")
    waves, prefix, final, dense = {}, {}, {}, {}
    for stage in plan["stages"]:
        digest = plan_sha if stage == "prefix" else gate_sha
        _, work = collector.validate(root, stage, digest)
        w = read(root/(stage+"-wave.json"))
        check(w["stage"] == stage and w["digest"] == digest and w["codes"] == [0]*8 and w["work"] == work
              and w["devices"] == 2 and abs((stamp(w["completed"])-stamp(w["created"])).total_seconds()
              -w["seconds"]) < .1, "Wave mismatch")
        if stage != "prefix":
            check(last < stamp(w["created"]), "Overlapping stages")
        last = stamp(gate["created"] if stage == "prefix" else w["completed"])
        waves[stage] = w
        target = prefix if stage == "prefix" else final
        partial = {}
        for batch in work:
            for rid in batch:
                path = root/("prefix" if stage == "prefix" else "final")/(rid+".json")
                rec = read(path)
                row = plan["rows"][rid]
                subset = plan["corpora"][row["dataset"]].get("subsets",{}).get(str(row["train_bytes"]))
                verify_row(rec,row,stage,w,files[path.with_suffix(".pt")],plan_sha,gate_sha,subset)
                check(rid not in target, "Repeated continuation")
                if stage != "prefix":
                    verify_resume(prefix[rid], rec)
                partial[rid] = rec
        target.update(allocation(w, partial))
    check(prefix.keys() == final.keys() == plan["rows"].keys(), "Missing trial")
    for worker in range(2):
        _, subset = replay.contract(root, worker, gate_sha)
        for rid, row in subset.items():
            b = final[rid]
            d = read(root/"dense"/(rid+".json"))
            corpus = plan["corpora"][row["dataset"]]
            check(d["data"] == b["data"] and d["data"]["manifest_sha256"] == corpus["manifest_sha256"]
                  and d["data"]["source_sha256"] == corpus["source_sha256"] and d["row"] == row
                  and d["run_id"] == rid and d["plan"] == plan_sha and d["gate"] == gate_sha
                  and d["checkpoint_sha256"] == b["checkpoint_sha256"] and d["code"] == gate["dense"]
                  and d["dense_helper_sha256"] == HELPER_SHA256 and d["worker"] == worker and d["gpu"] == str(worker)
                  and d["final_sha256"] == files[root/"final"/(rid+".json")], "Audit bindings")
            size = corpus["split_bytes"]["validation"]
            check(d["status"] == "completed" and d["primary_exact"] and d["primary_targets"] == 8192
                  and d["validation"] == b["validation"][-1] and d["train"] == b["train"][-1]
                  and d["split"] == "validation" and d["validation_bytes"] == size
                  and d["count"] == (size-1)//64*64 == d["chunks"]*64 and isfinite(d["loss"]) and d["loss"] > 0
                  and last < stamp(d["started"]) < stamp(d["completed"]), "Dense replay mismatch")
            dense[rid] = d
    for key in ("prefix", "final", "dense"):
        check({p.stem for p in (root/key).glob("*.json")} == plan["rows"].keys(), "Unexpected record")
    if reuse:
        for ids in plan["panels"].values():
            check(len({(prefix[i]["train"][0],prefix[i]["validation"][0]) for i in ids}) == 1, "Initialization drift")
        pairs = []
    else:
        pairs = warmups(plan["panels"], prefix)
        check(len(pairs) == 64, "Expected warmup pairs")
    audit = dict(status="passed", manifest_sha256=file_sha(report/"pod-files.sha256"), pod_files=len(files),
                 plan=plan_sha, gate=gate_sha, queries=timing, issued=issued["issued"], sealed=gate["created"],
                 checkpoints=checkpoints, profiles=profiles, reused_profiles=4 if reuse else 0, completed=len(final), dense_exact=len(dense), warmup_pairs=pairs,
                 waves=waves, exclusions=[], policy_exclusion=issued.get('exclusions'), failed_training_workers=0, workers=8*len(waves))
    return audit, plan, gate, issued, prefix, final, dense

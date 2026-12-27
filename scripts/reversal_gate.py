"""Fit on old data, issue prefix-only forecasts, run four raw Qwen orders, seal before resuming."""
from collections import defaultdict
import os
from pathlib import Path
import statistics
import sys
import time

from scripts import gap_qwen as q, reversal_collect as rc
from scripts.gap_gate import combine
from scripts.reversal_text import TITLES
from tdmodel import gap_forecast as gf, reversal
from tdmodel.horizon_collect import now
from tdmodel.horizon_metrics import check, read
from tdmodel.trajectory_collect import file_sha, write_json

PREVIOUS = Path("reports/gap-match-2026-12-27/fitted.json")
GAP_SHA = "7ffc08534d17d6ad4e18c27dc7c225dd4d1040485b66c13148075e2c2ee374ae"
ARCH = {"ema_ssm":"gated exponential-trace state space", "causal_mixer":"causal temporal MLP mixer"}


def fit():
    check(file_sha(PREVIOUS) == GAP_SHA, "Prior gap model changed")
    return dict(model=reversal.fit(), gap=read(PREVIOUS)["model"], original_sha=GAP_SHA)


def issue(root, digest):
    plan, work = rc.validate(root, "prefix", digest)
    w = read(root/"prefix-wave.json")
    check(w["digest"] == digest and w["work"] == work and w["codes"] == [0]*8, "Incomplete prefixes")
    fixed = read(root/"fitted.json")
    check(fixed == fit(), "Model changed since fit")
    inputs, context, receipts = {}, {}, {}
    for panel, ids in plan["panels"].items():
        row = plan["rows"][ids[0]]
        context[panel] = dict(dataset=TITLES[row["dataset"]], architecture=ARCH[row["architecture"]],
                              **{k:row[k] for k in ("steps", "train_bytes", "parameters")})
        for rid in ids:
            path = root/"prefix"/(rid+".json")
            r = read(path)
            check(r["row"] == plan["rows"][rid] and r["stage"] == "prefix" and r["plan"] == digest
                  and r["gate"] is None and r["updates"]*5 == row["steps"] and r["targets"] == 512*r["updates"]
                  and r["gpu"] == panel[-1], "Invalid input")
            inputs[rid] = dict(train=r["train"], validation=r["validation"],
                               **{k:r["row"][k] for k in gf.INPUT_KEYS-{"train","validation"}})
            receipts[str(path.relative_to(root))] = file_sha(path)
    start = time.perf_counter()
    predictions = {i:reversal.predict(fixed["model"], x) for i,x in inputs.items()}
    split = time.perf_counter()
    gaps = {i:gf.predict(fixed["gap"], x) for i,x in inputs.items()}
    return dict(issued=now(), plan=digest, weights=plan["weights"], fit=file_sha(root/"fitted.json"),
                cpu=dict(reversal_suite_s=split-start, gap_suite_s=time.perf_counter()-split),
                panels=plan["panels"], context=context, inputs=inputs, prefix=receipts, predictions=predictions,
                gaps={i:{m:g[m]["validation"] for m in ("gap_ratio","gap_ridge_no_speed")} for i,g in gaps.items()})


def query(root, digest, gpu):
    check(os.environ["CUDA_VISIBLE_DEVICES"] == gpu and gpu in ("0","1"), "Device drift")
    check(file_sha(root/"issued.json") == digest, "Different issue")
    issued = read(root/"issued.json")
    plan, _ = rc.validate(root, "prefix", issued["plan"])
    check(issued["panels"] == plan["panels"] and issued["weights"] == plan["weights"], "Plan drift")
    manifest = read(root/"weights.json")
    check(manifest["model"] == q.MODEL and manifest["revision"] == q.REV, "Different LLM")
    verification = dict(line.split() for line in (root/"logs/weights.log").read_text().splitlines())
    check(verification == manifest["sha256"], "Missing weight verification")
    out = root/"qwen"
    model, tok, env = q.load_model(Path("model"))
    warm = q.choice(model, tok, dict(prompt="Reply A, B, C or D with one letter."))
    write_json(out/f"env{gpu}.json", dict(env, warmup=warm))
    for p in sorted(issued["panels"]):
        if p[-1] == gpu:
            records = [q.choice(model, tok, q.prompt(issued,p,"raw",j)) for j in range(4)]
            write_json(out/(p+".json"), dict(issued=digest, device=int(gpu), records=records))
            print(p, "complete", flush=True)


def decode(issued, panel, records):
    check(len(records) == 4, "Expected four orders")
    scores = defaultdict(list)
    for j, r in enumerate(records):
        spec = q.prompt(issued, panel, "raw", j)
        check(r["query"] == spec and r["code"] == file_sha(q.__file__) and r["revision"] == q.REV
              and r["model"] == q.MODEL and r["input_tokens"]>0 and r["gpu_s"]>0, "Query drift")
        vals = r["option_p"]
        check(len(vals)==4 and all(0<=z<=1 for z in vals) and abs(sum(vals)-1)<1e-5 and
              r["output_tokens"]==1 and r["response"]=="ABCD"[vals.index(max(vals))], "Malformed vote")
        for i,v in zip(spec["ids"], vals):
            scores[i].append(v)
    return {i:statistics.mean(v) for i,v in scores.items()}


def rank(issued, scores):
    ranks = defaultdict(dict)
    for p, ids in issued["panels"].items():
        raw = {i:scores[i] for i in ids}
        x = issued["inputs"]
        row = x[ids[0]]
        high = 512*row["steps"]/row["train_bytes"] >= 10
        # Historical high exposure favored small rates. Lower exposure winners differed by architecture.
        preference = ([0,1,2,3] if high else [2,3,1,0] if row["parameters"] == 429312 else [3,2,1,0])
        ranks["exposure"][p] = sorted(ids,key=lambda i:preference.index(rc.RATES.index(x[i]["lr"])))
        ranks["early"][p] = sorted(ids,key=lambda i:(x[i]["validation"][-1],i))
        ranks["llm"][p] = sorted(ids,key=lambda i:(-raw[i],i))
        for name in (*reversal.METHODS, "gap_ratio", "gap_ridge_no_speed"):
            estimates = {i:(issued["predictions"][i][name]["validation"] if name in reversal.METHODS
                            else issued["gaps"][i][name]) for i in ids}
            ranks[name][p] = sorted(ids,key=lambda i:(estimates[i],i))
            if name in ("gap_ratio","reversal"):
                for w in ((.75,) if name == "gap_ratio" else (.25,.50,.75)):
                    fused = combine(raw, estimates, w)
                    ranks[f"fusion{int(w*100)}_{name}"][p] = sorted(ids,key=lambda i:(-fused[i],-raw[i],i))
        # Risk-based alternatives, in nats per unit predicted probability.
        for penalty in (.05,.15):
            def adjusted(i):
                result = issued["predictions"][i]["reversal"]
                return (result["validation"]+penalty*result["risk"], i)
            ranks[f"penalty{int(100*penalty)}"][p] = sorted(ids,key=adjusted)
    return dict(ranks)


def seal(root, digest):
    issued = read(root/"issued.json")
    check(all(issued[k]==v for k,v in issue(root, digest).items() if k not in ("issued","cpu")), "Forecast drift")
    sha = file_sha(root/"issued.json")
    bindings = dict(issued["prefix"])
    for name in ("fitted.json","prefix-wave.json","qwen/env0.json","qwen/env1.json","logs/weights.log"):
        bindings[name] = file_sha(root/name)
    scores, usage = {}, {}
    for p in issued["panels"]:
        name = "qwen/"+p+".json"
        bindings[name] = file_sha(root/name)
        d = read(root/name)
        check(d["issued"] == sha and d["device"] == int(p[-1]), "Different query source")
        scores.update(decode(issued, p, d["records"]))
        usage[p] = {k:sum(r[k] for r in d["records"]) for k in ("input_tokens","output_tokens","gpu_s")}
    return dict(created=now(), plan=digest, issued=sha, bindings=bindings, scores=scores, usage=usage,
                predictions=issued["predictions"], rankings=rank(issued, scores))


if __name__ == "__main__":
    root, mode = Path(sys.argv[1]), sys.argv[2]
    check(not (root/"final").exists(), "No decisions after continuation")
    if mode == "fit":
        check(not (root/"prefix").exists(), "Fit before fresh runs")
        write_json(root/"fitted.json",fit())
    elif mode == "query":
        query(root, sys.argv[3], sys.argv[4])
    else:
        check(mode in ("issue","seal"), "Expected fit, issue, query or seal")
        write_json(root/("issued.json" if mode=="issue" else "gate.json"),
                   (issue if mode=="issue" else seal)(root, sys.argv[3]))

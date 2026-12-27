"""Paired prompt experiment on locked, prefix-only numeric data.

Use the signed-in CLI only for the explicit 'run' stage. Both permutations and
all four arms are retained. No endpoint or trajectory is available at issue.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import random
import subprocess
import tempfile
import time

import numpy as np

from tdmodel.horizon_collect import now
from tdmodel.horizon_metrics import check, read
from tdmodel.simulation_collect import design, se
from tdmodel.simulation_forecast import PLAN, issue
from tdmodel.trajectory_collect import file_sha, write_json

MODEL = "gpt-6.3-astra"
ARMS = ("raw", "assisted", "short", "short_assisted")
ORDERS = (71, 93)
ASSIST = ("adaptive", "gain_ridge", "gain_neighbors", "prefix_power")
FLAGS = ["--ephemeral", "--skip-git-repo-check", "--sandbox", "read-only", "--ignore-user-config",
         "--web-search", "disabled", "--no-read-memories", "--no-subagents", "--effort", "medium",
         "--color", "never", "--model", MODEL, "--json"]


def request(issued, arm, order):
    check(arm in ARMS and order in ORDERS, "Unknown condition")
    aided, short = arm.endswith("assisted"), arm.startswith("short")
    rows = {r["run_id"]:r for r in design()}
    rng = random.Random(order)
    panels = []
    links = {}
    for p, ids in issued["panels"].items():
        sample = list(ids)
        rng.shuffle(sample)
        candidates = []
        for j, rid in enumerate(sample):
            if short and rid not in issued["shortlists"]["screen"][p]:
                continue
            alias = p+str(j+1)
            links[alias] = rid
            x = issued["inputs"][rid]
            cfg = dict(id=alias, lr=x["lr"], schedule=x["schedule"], loss=x["loss"])
            if aided:
                cfg["estimates"] = {m:[round(issued["forecasts"][m][rid][i],6) for i in (5,10,15)] for m in ASSIST}
            candidates.append(cfg)
        row = rows[ids[0]]
        arch = row["architecture"]
        panels.append(dict(panel=p, architecture=arch, parameters=se.SPECS[arch]["parameters"],
                           steps=row["steps"], candidates=candidates))
    prompt = (
        "This is a blinded numeric forecast benchmark. No tools, files, web or external context. "
        "Forecast each run's validation cross-entropy (nats per byte, lower is better) at "
        "25%,30%,35%,40%,45%,50%,55%,60%,65%,70%,75%,80%,85%,90%,95%,100% of total updates. "
        "Return one JSON object mapping each candidate id to exactly 16 numbers in that order, "
        "no commentary. Minimize mean absolute error and preserve within-panel ranking at the end. "
        "Input loss has five values at 0%,5%,10%,15%,20%. Same fixed validation sample. "
        "WikiText-2 raw byte language modeling, context 64, batch 8, AdamW betas 0.9/0.95, decay 0.075, "
        "grad clip 1, dropout 0.1. Peak LR after 5% linear warmup, then either flat or cosine to 10% of peak. "
        "Each panel shares initialization and data order. Gated CNN uses 4 residual dilated GLU blocks. "
        "RoPE decoder uses 4 pre-norm rotary attention and SwiGLU blocks. IDs are arbitrary. ")
    if aided:
        prompt += ("Additional uncertain estimates at 50%,75%,100% use a GRU time alignment (adaptive), "
                   "joint gain regression or neighbors from 1600/3200-step GRU/LSTM/TCN histories, "
                   "and an individual power law from this prefix. They may extrapolate poorly. ")
    prompt += json.dumps(panels, separators=(",",":"), allow_nan=False)
    return dict(arm=arm, order=order, mapping=links, prompt=prompt)


def decode(answer, mapping):
    def unique(items):
        check(len(dict(items)) == len(items), "Duplicate candidate")
        return dict(items)
    forecasts = json.loads(answer, object_pairs_hook=unique)
    check(isinstance(forecasts,dict) and set(forecasts) == set(mapping), "Wrong candidate set")
    for curve in forecasts.values():
        check(isinstance(curve,list) and len(curve)==16 and
              all(type(x) in (float,int) and math.isfinite(x) and x>=0 for x in curve), "Invalid curve")
    return {mapping[k]:v for k,v in forecasts.items()}


def invoke(task):
    folder, query = task
    folder.mkdir()
    write_json(folder/"request.json",query)
    props = {k:dict(type="array",items=dict(type="number"),minItems=16,maxItems=16) for k in query["mapping"]}
    schema = dict(type="object",properties=props,required=list(props),additionalProperties=False)
    version = subprocess.check_output(["codex","--version"],text=True).strip()
    for retry in range(2):
        receipt = dict(started=now(), cli=version, flags=FLAGS, schema=schema, model=MODEL,
                       request_sha256=file_sha(folder/"request.json"), attempt=retry+1)
        start = time.monotonic()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)/"schema.json"
                write_json(path,schema)
                p = subprocess.run(["codex","exec",*FLAGS,"--output-schema",str(path),"-"], cwd=tmp,
                                   input=query["prompt"],capture_output=True,text=True,timeout=420)
            # Keep numeric messages and token counts only. No auth, session IDs or reasoning text.
            events = [json.loads(line) for line in p.stdout.splitlines() if line.strip()]
            items = [e["item"] for e in events if e["type"].startswith("item.")]
            receipt.update(exit_code=p.returncode,item_types=[i["type"] for i in items],
                           usage=[e["usage"] for e in events if e["type"]=="turn.completed"])
            check(p.returncode==0 and len(receipt["usage"])==1, "Incomplete CLI turn")
            check(all(i["type"] in ("reasoning","agent_message") for i in items), "Unexpected tool use")
            answers = [e["item"]["text"] for e in events if e["type"]=="item.completed"
                       and e["item"]["type"]=="agent_message"]
            check(len(answers)==1, "Expected a single answer")
            receipt["answer"] = answers[0]
            receipt["forecasts"] = decode(answers[0],query["mapping"])
            receipt.update(status="ok", completed=now(), elapsed_s=time.monotonic()-start)
            write_json(folder/"response.json",receipt)
            print(folder.name,"ok",round(receipt["elapsed_s"],1),flush=True)
            return
        except (ValueError, subprocess.TimeoutExpired, KeyError) as exc:
            receipt.update(status="failed",error=type(exc).__name__,completed=now(),elapsed_s=time.monotonic()-start)
            write_json(folder/f"failed-{retry}.json",receipt)
            print(folder.name,"invalid attempt",retry+1,flush=True)
    raise ValueError(f"Failed both attempts for {folder.name}")


def locked(root):
    data = read(root/"issued.json")
    data.pop("created")
    check(data == issue(root), "Numeric prediction replay differed")
    return data


def rollup(root, issued):
    predictions, receipts, usage = {}, {}, {}
    for arm in ARMS:
        samples, counts = [], []
        for order in ORDERS:
            directory = root/"frontier"/f"{arm}-{order}"
            req = read(directory/"request.json")
            res = read(directory/"response.json")
            check(req == request(issued,arm,order) and res["status"]=="ok" and res["flags"]==FLAGS
                  and res["request_sha256"]==file_sha(directory/"request.json"), "Request mismatch")
            sample = decode(res["answer"],req["mapping"])
            check(res["forecasts"]==sample, "Response mismatch")
            samples.append(sample)
            for path in sorted(directory.glob("*.json")):
                receipts[str(path.relative_to(root))] = file_sha(path)
                counts.extend(read(path).get("usage",[]))
        check(set(samples[0])==set(samples[1]), "Different support")
        predictions["frontier_"+arm] = {rid:np.mean([s[rid] for s in samples],axis=0).tolist()
                                        for rid in samples[0]}
        usage[arm] = dict(candidates_per_call=len(samples[0]), completed_turns=len(counts),
                          totals={k:sum(x[k] for x in counts) for k in counts[0]})
    return dict(model=MODEL, orders=list(ORDERS), receipts=receipts, usage=usage, predictions=predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=("run","gate"))
    a = parser.parse_args()
    root = a.root
    issued = locked(root)
    if a.stage=="run":
        directory = root/"frontier"
        directory.mkdir()
        tasks = [(directory/f"{arm}-{i}",request(issued,arm,i)) for i in ORDERS for arm in ARMS]
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(invoke,tasks))
        return
    write_json(root/"frontier.json",rollup(root,issued))
    write_json(root/"gate.json",dict(plan=PLAN, prefix=issued["prefix"], forecasts=file_sha(root/"issued.json"),
                                     frontier=file_sha(root/"frontier.json"), locked=now()))


if __name__ == "__main__":
    main()

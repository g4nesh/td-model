"""Validate the end-to-end study on the Mac without loading pickled GPU states."""
from pathlib import Path
import sys

import numpy as np

from scripts import portfolio_run as pr, reversal_audit as old, portfolio_analysis as analysis
from tdmodel.horizon_metrics import read, check
from tdmodel.trajectory_collect import file_sha


def manifest(root, path):
    expected = {}
    for line in path.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        key = str(Path(name).relative_to(root))
        check(key not in expected and ".." not in Path(key).parts,"Invalid manifest path")
        expected[key] = digest
    observed = {}
    for f in sorted(root.rglob("*")):
        check(not f.is_symlink(),"Unexpected symlink")
        if f.is_file():
            observed[str(f.relative_to(root))] = file_sha(f)
    check(observed==expected, "Transferred files changed or extra "+str(set(expected)^set(observed))[:160])
    return observed


def close(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(close(x[k],y[k]) for k in x)
    if isinstance(x,list):
        return len(x)==len(y) and all(close(a,b) for a,b in zip(x,y))
    if type(x)==float:
        return np.isclose(x,y,rtol=1e-8,atol=1e-10)
    return x==y


def portable(meta):
    return {k:old.collector.subset_binding(v) if k in ("train","validation") else v for k,v in meta.items()}


def verify(root, report, series):
    folder = root/series
    files = manifest(folder,root/(series+".sha256"))
    load = lambda name:read(folder/(name+".json"))
    plan,gate,issue,model = map(load,("plan","gate","issued","fit"))
    if series in ("A","B"):
        module = pr
        sources = pr.SOURCES
        fitted = dict(old=read(pr.FROZEN),new=pr.rp.fit())
    else:
        if series == "F":
            from scripts import portfolio_cross as module
        elif series == "E":
            from scripts import portfolio_grid as module
        else:
            from scripts import portfolio_transfer as module
        sources = module.SOURCES
        fitted = module.fit()
    check((plan["panels"],plan["rows"])==module.design(series),"Design drift")
    check(plan["sources"]=={f:file_sha(f) for f in sources} and plan["profiles"]==module.profiles(root),
          "Sources or preflight changed")
    check(plan["frozen"]==pr.SHA==file_sha(pr.FROZEN) and plan["fit"]==files["fit.json"]
          and close(model,fitted),"Check fitted model")
    check(gate["plan"]==files["plan.json"] and gate["issued"]==files["issued.json"],"Gate drift")
    text = pr.text if series in ("A","B") else module.corpus(series)
    check(all(text.audit_dataset(k)==v for k,v in plan["corpora"].items()),"Corpus drift")
    cache = {}
    waves = {}
    responses = {}
    stamp = old.stamp
    last = stamp(plan["created"])
    for stage in pr.STAGES:
        wave = waves[stage] = load(stage+"-wave")
        work = pr.allocation(plan,stage,gate)
        check(wave["codes"]==[0]*8 and wave["work"]==work, "Worker coverage")
        check(wave["digest"]==files["plan.json" if stage=="prefix" else "gate.json"],"Wrong wave binding")
        left,right = old._elapsed(wave,duration="seconds")
        check(left>=last,"Overlapping waves")
        if stage=="selected":
            check(last<=stamp(gate["created"])<=left,"Forecast timing mismatch")
        last=right
        for worker,batch in enumerate(work):
            for i in batch:
                row = plan["rows"][i]
                name = row["dataset"]
                k = (name,row["train_bytes"])
                if k not in cache:
                    cache[k] = portable(text.load_subset(row)[1])
                if stage=="test":
                    t = load("test/"+i)
                    final = load("final/"+i)
                    z = t["test"]
                    size = plan["corpora"][name]["split_bytes"]["test"]
                    check(t["gate"]==files["gate.json"] and t["checkpoint"]==final["checkpoint_sha256"]
                          and t["validation"]==final["validation"][-1] and t["train"]==final["train"][-1]
                          and left<=stamp(t["completed"])<=right and np.isfinite(z["loss"])
                          and z["loss"]>=0 and z["validation_bytes"]==size and z["count"]==(size-1)//64*64,
                          "Dense test or CUDA endpoint replay mismatch")
                    responses[i] = dict(validation=final["validation"],train=final["train"],
                                        test=z["loss"],count=z["count"])
                    continue
                sub = ("prefix/" if stage=="prefix" else "final/")+i
                rec = load(sub)
                meta = cache[k]
                corpus = dict(plan["corpora"][name],subsets={str(k[1]):meta["train"]},validation=meta["validation"])
                a,b = old._row(rec,row,stage,corpus,files)
                check(left<=a<b<=right and rec["gpu"]==str(worker//4),"Timing or GPU mismatch")
                if stage=="prefix":
                    check(gate["prefix"][i]==files[sub+".json"], "Changed prefix receipt")
                    x = dict(train=rec["train"],validation=rec["validation"],
                             **{key:row[key] for key in pr.gf.INPUT_KEYS-{"train","validation"}})
                    check(issue["inputs"][i]==x,"Leaked or changed model input")
                else:
                    old._resume(load("prefix/"+i),rec)
    check(responses.keys()==plan["rows"].keys(),"Incomplete test")
    for p,ids in plan["panels"].items():
        orders,est = module.rank(model,{i:issue["inputs"][i] for i in ids},plan["rows"][ids[0]]["architecture"])
        check(orders=={m:by_group[p] for m,by_group in gate["rankings"].items()} and
              close(est,{i:issue["forecasts"][i] for i in ids}),"Ranking or forecast replay failed for "+p)
    training_s = sum(waves[s]["seconds"] for s in ("prefix","selected","rest"))
    selected_s = sum(waves[s]["seconds"] for s in ("prefix","selected"))
    targets = sum(r["steps"]*512 for r in plan["rows"].values())
    audit = dict(status="passed",files=len(files),runs=len(responses),forecasts=len(gate["rankings"]),
                 gate=files["gate.json"],test_targets=sum(v["count"] for v in responses.values()),
                 training_targets=targets,screen_targets=targets*3//5,
                 training_wall_s=training_s,screen_wall_s=selected_s,query_s=issue["seconds"],
                 test_wall_s=waves["test"]["seconds"],
                 stages={k:v["seconds"] for k,v in waves.items()},
                 timing="Two allocated devices. Per-stage wall times include startup, evaluation and checkpointing. "
                        "Screen time sums prefix and selected waves. Excludes audit pair, dense test and setup.")
    report.mkdir(exist_ok=True, parents=True)
    for key,value in dict(audit=audit,trajectories=responses,gate=gate,plan=plan,issued=issue,fit=model).items():
        analysis.save(report/(key+".json"),value)
        if key in ("gate","plan","issued","fit"):
            check(file_sha(report/(key+".json"))==files[key+".json"],"Hash mismatch in copied report")
    analysis.analyze(report)
    print(audit)


if __name__=="__main__":
    root,report = map(Path,sys.argv[1:3])
    for series in sys.argv[3:]:
        verify(root,report/series,series)

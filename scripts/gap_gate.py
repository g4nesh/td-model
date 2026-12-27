"""Offline prospective inference. Forecast from prefixes, then seal Qwen and equal-cost policies."""
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics
import sys
import time

from scripts.gap_collect import plan_for
from scripts.gap_version import issued_sources
from scripts.gap_qwen import ARMS, REV, prompt
from scripts.simulate_prefix import simulate
from tdmodel import gap_forecast as gf
from tdmodel.horizon_collect import now
from tdmodel.horizon_metrics import check,read
from tdmodel.trajectory_collect import file_sha,write_json

PLAN="4e8f9f3c75e693e346148a51401149f9247ca2eaa19a74deaa6c9e1b9ff0c163"
SOURCES=("scripts/gap_gate.py","scripts/gap_qwen.py","tdmodel/gap_forecast.py","scripts/simulate_prefix.py",
         "scripts/transfer_qwen.py","scripts/simulation_local.py")
WEIGHTS=(.25,.5,.75)


def standardized(scores):
    mu=statistics.mean(scores.values())
    sd=statistics.pstdev(scores.values())
    return {i:(x-mu)/sd if sd>1e-12 else 0. for i,x in scores.items()}


def combine(raw,estimates,weight):
    check(set(raw)==set(estimates) and 0<=weight<=1,"Fusion support")
    a,b=standardized(raw),standardized(estimates)
    return {i:(1-weight)*a[i]-weight*b[i] for i in raw}


def local_variants(x):
    """Fixed, prefix-only extrapolations of gap change. No historical training labels."""
    train,val=x["train"],x["validation"]
    gap=[v-t for v,t in zip(val,train)]
    decay=(1-5**(-.4))/(2**.4-1)
    # Eliminate stationary difficulty mismatch between train and validation windows.
    growth=statistics.median([(gap[j]-gap[i])/math.log(j/i) for i in (1,2,3) for j in range(i+1,5)])
    growth=min(.3,max(-.05,growth*math.log(5)))
    power_train=max(.01,train[-1]-decay*(train[2]-train[-1]))
    remaining=x["steps"]*.8*512/x["train_bytes"]
    def endpoint(t,g):
        v=max(.01,t+g)
        return dict(validation=v,train=t,gap=v-t)
    return dict(gap_speed_fixed=endpoint(power_train,gap[-1]),
                gap_speed_log=endpoint(power_train,gap[-1]+growth),
                gap_speed_reuse=endpoint(power_train,gap[-1]+growth*remaining/(1+remaining)),
                gap_speed_shrink=endpoint(power_train,gap[-1]+.5*growth),
                validation_power_local=dict(validation=max(.01,val[-1]-decay*(val[2]-val[-1])),train=None,gap=None))


def bundle(root):
    check(file_sha(root/"plan.json")==PLAN,"Plan digest")
    plan=read(root/"plan.json")
    check(plan==plan_for(root),"Collection changed")
    return dict(plan=PLAN,weights=plan["weights"],model=gf.fit(),sources=issued_sources(SOURCES),
                fixed_weights=list(WEIGHTS),primary="50% standardized raw option probability, 50% standardized negative gap_ensemble NLL",
                recipe_controls=["current_cosine","previous_blend","llm_design","llm_advice","llm_endpoint"],
                additional="Raw Qwen shared for late fusion. Separate estimate prompts for averaging numerical endpoints.")


def issue(root):
    frozen=read(root/"fitted.json")
    check(frozen==bundle(root),"Fit changed")
    plan=read(root/"plan.json")
    inputs,context,receipts={}, {}, {}
    for p,ids in plan["panels"].items():
        row=plan["rows"][ids[0]]
        context[p]={k:row[k] for k in ("steps","train_bytes","parameters","dataset","architecture")}
        context[p]["dataset"]={"war":"War and Peace","lesmis":"Les Misérables"}[row["dataset"]]
        context[p]["architecture"]={"ema_ssm":"gated exponential-trace state space","causal_mixer":"causal temporal MLP mixer"}[row["architecture"]]
        for i in ids:
            recpath=root/"prefix"/(i+".json")
            r=read(recpath)
            check(r["row"]==plan["rows"][i] and r["updates"]==row["steps"]//5 and r["stage"]=="prefix"
                  and r["plan"]==PLAN and r["gate"] is None and r["targets"]==512*r["updates"],"Wrong prefix")
            inputs[i]=dict(train=r["train"],validation=r["validation"],
                           **{k:r["row"][k] for k in gf.INPUT_KEYS-{"train","validation"}})
            receipts[str(recpath.relative_to(root))]=file_sha(recpath)
    t=time.monotonic()
    forecasts=defaultdict(dict)
    for i,x in inputs.items():
        for m,f in gf.predict(frozen["model"],x).items():
            forecasts[m][i]=f
    numeric_s=time.monotonic()-t
    t=time.monotonic()
    old_curves={}
    for i,x in inputs.items():
        # Matched input ablation. The historical fit and fusion rule are unchanged.
        masked=gf.predict(frozen["model"],dict(x,train=x["validation"]))
        forecasts["gap_masked"][i]=masked["gap_ensemble"]
        for m,f in local_variants(x).items():
            forecasts[m][i]=f
        old_curves[i]=simulate(dict(steps=x["steps"],lr=x["lr"],schedule=x["schedule"],
                                    loss=x["validation"]))["trajectory_nll"]["blend_half"]
        forecasts["previous_blend"][i]=dict(validation=old_curves[i][-1],train=None,gap=None)
    return dict(issued=now(),plan=PLAN,weights=frozen["weights"],fit=file_sha(root/"fitted.json"),sources=frozen["sources"],
                panels=plan["panels"],context=context,inputs=inputs,prefix=receipts,forecasts=forecasts,
                previous_curves=old_curves,cpu=dict(historical_predictions_s=numeric_s,controls_s=time.monotonic()-t))


def decode(root,issued):
    all_scores={a:{} for a in (*ARMS,"estimate")}
    records={}
    bindings=dict(issued["prefix"])
    bindings["fitted.json"]=file_sha(root/"fitted.json")
    bindings["prefix-wave.json"]=file_sha(root/"prefix-wave.json")
    for p,ids in issued["panels"].items():
        path=root/"qwen"/(p+".json")
        data=read(path)
        check(data["issued"]==file_sha(root/"issued.json") and data["device"]==int(p[3]),"Different query source")
        bindings[str(path.relative_to(root))]=file_sha(path)
        output={a:defaultdict(list) for a in all_scores}
        by_arm=defaultdict(dict)
        for rec in data["records"]:
            q=rec["query"]
            a,j=q["arm"],q["order"]
            check(j not in by_arm[a] and q==prompt(issued,p,a,j) and rec["code"]==file_sha("scripts/transfer_qwen.py" if a=="estimate" else "scripts/gap_qwen.py")
                  and rec["revision"]==REV and rec["input_tokens"]>0 and rec["gpu_s"]>0,"Query drift")
            by_arm[a][j]=rec
            if a=="estimate":
                vals=json.loads(rec["response"])
                check(len(vals)==4 and all(0<=z<10 for z in vals) and rec["output_tokens"]==29,"Malformed endpoint")
            else:
                vals=rec["option_p"]
                check(len(vals)==4 and all(0<=z<=1 for z in vals) and abs(sum(vals)-1)<1e-5 and
                      rec["output_tokens"]==1 and rec["response"]=="ABCD"[vals.index(max(vals))],"Malformed vote")
            for i,v in zip(q["ids"],vals):
                output[a][i].append(v)
        check(set(by_arm)==set(all_scores),"Arm coverage")
        for a in output:
            check(set(by_arm[a])==({0,2} if a=="estimate" else set(range(4))),"Order coverage")
            all_scores[a].update({i:statistics.mean(output[a][i]) for i in ids})
        records[p]={a:{k:math.fsum(r[k] for r in v.values()) if k=="gpu_s" else sum(r[k] for r in v.values())
                       for k in ("gpu_s","input_tokens","output_tokens")} for a,v in by_arm.items()}
    return all_scores,records,bindings


def rank_all(issued,scores):
    ranks=defaultdict(dict)
    for p,ids in issued["panels"].items():
        raw={i:scores["raw"][i] for i in ids}
        def desc(v):
            return sorted(ids,key=lambda i:(-v[i],i))
        for a,name in (("raw","llm"),("advice","llm_advice"),("design","llm_design")):
            ranks[name][p]=desc(scores[a])
        ranks["llm_endpoint"][p]=sorted(ids,key=lambda i:(scores["estimate"][i],i))
        ranks["current_cosine"][p]=sorted(ids,key=lambda i:(issued["inputs"][i]["schedule"]!="cosine",
                                              issued["inputs"][i]["validation"][-1],i))
        for m,forecasts in issued["forecasts"].items():
            y={i:forecasts[i]["validation"] for i in ids}
            ranks[m][p]=sorted(ids,key=lambda i:(y[i],i))
            for w in WEIGHTS:
                values=combine(raw,y,w)
                key="primary" if m=="gap_ensemble" and w==.5 else f"fusion{int(w*100)}_{m}"
                ranks[key][p]=sorted(ids,key=lambda i:(-values[i],-raw[i],i))
            ranks["average_"+m][p]=sorted(ids,key=lambda i:(scores["estimate"][i]+y[i],i))
    return dict(ranks)


def seal(root):
    issued=read(root/"issued.json")
    check(all(issued[k]==v for k,v in issue(root).items() if k not in ("issued","cpu")),"Forecast drift")
    scores,usage,bindings=decode(root,issued)
    return dict(created=now(),plan=PLAN,issued=file_sha(root/"issued.json"),scores=scores,usage=usage,
                bindings=bindings,rankings=rank_all(issued,scores),dense=file_sha("scripts/gap_dense.py"))


if __name__=="__main__":
    root=Path(sys.argv[1])
    check(not (root/"final").exists(),"No new decisions after starting suffixes")
    if sys.argv[2]=="fit":
        write_json(root/"fitted.json",bundle(root))
        write_json(root/"historical.json",gf.historical_diagnostics())
    elif sys.argv[2]=="issue":
        check(read(root/"prefix-wave.json")["codes"]==[0]*8,"Missing prefix")
        write_json(root/"issued.json",issue(root))
    elif sys.argv[2]=="seal":
        write_json(root/"gate.json",seal(root))
    else:
        raise ValueError("Expected fit, issue or seal")

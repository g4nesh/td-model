"""After-outcome ablation. Would a fixed menu have produced the same finalists for less work?"""
from pathlib import Path
import sys

from scripts.transfer_qwen import ORDERS
from tdmodel.horizon_metrics import read, check
from tdmodel.trajectory_collect import write_json
from tdmodel.transfer_cost import cost_for, dense_deploy
from tdmodel.transfer_metrics import evaluate


def direct(issued,gate):
    choices={m:gate["choices"][m] for m in ("full","design_qwen","design_draw","default","qwen_all","adaptive_schedule_3")}
    for strategy,schedule in (("all_cosine","cosine"),("all_flat","flat")):
        choices[strategy]={p:[i for i in ids if issued["visible"][i]["schedule"]==schedule]
                           for p,ids in issued["panels"].items()}
    for m in ("design_qwen","design_draw"):
        choices[m+"_only"]={p:[pair[0]] for p,pair in choices[m].items()}
    return choices


def shortcut_cost(choices,panels,prefix,suffix,proposal,ranking):
    costs={}
    for m,groups in choices.items():
        costs[m]={}
        for p,keep in groups.items():
            start=panels[p] if m in ("qwen_all","adaptive_schedule_3") else keep
            calls=[] if m=="default" else [proposal[p]]
            if m=="qwen_all":
                calls.extend(ranking[p])
            costs[m][p]=cost_for({i:prefix[i] for i in start},{i:suffix[i] for i in start},keep,calls)
    return costs


def compare(report):
    data=read(report/"replay-data.json")
    issued=data["issued"]
    gate=read(report/"gate.json")
    truth={i:y[-1] for i,y in data["truth"].items()}
    panels=issued["panels"]
    choices=direct(issued,gate)
    prefix,suffix={},{}
    for i in truth:
        row=data["endpoint_and_updates"][i]
        h=row["row"]["steps"]
        prefix[i]=dict(updates=h//5,gpu_s=row["prefix_gpu_s"])
        suffix[i]=dict(updates=4*h//5,gpu_s=row["suffix_gpu_s"])
    proposal={p:read(report/"proposal"/(p+".json")) for p in panels}
    ranking={p:[read(report/"ranking"/f"{p}-qwen_all-{order}.json") for order in ORDERS] for p in panels}
    costs=shortcut_cost(choices,panels,prefix,suffix,proposal,ranking)
    out=evaluate(panels,truth,choices,costs)
    check(out["policies"]["full"]["totals"]==read(report/"search.json")["policies"]["full"]["totals"],
          "Baseline drift")
    out["dense"]=dense_deploy(panels,choices,truth,data["dense"])
    out["same_as_adaptive_schedule_3"]={p:set(choices["all_cosine"][p])==set(choices["adaptive_schedule_3"][p])
                                        for p in panels}
    out["scope"]=("Post-hoc comparison against the original six-run reference. Direct schedules use all three "
                  "pool rates and charge the shared proposal but no rejected prefixes. Design methods are members "
                  "of this pool. Conditioning on the suggested rates can favor the designers. Do not compare "
                  "these scores to scores normalized on the independent proposal set. GPU totals are replay estimates.")
    return out


if __name__=="__main__":
    directory=Path(sys.argv[1])
    write_json(directory/"shortcuts.json",compare(directory))

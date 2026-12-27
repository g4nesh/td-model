"""Exploratory paired-error scenarios, frozen separately during live execution.

Every historical source contributes one coherent six-way forecast-error vector.
No independence assumption over six errors, no target outcomes, no calibration claim.
"""
from itertools import combinations
import math
from pathlib import Path
import sys

from scripts.simulate_prefix import REPORT
from tdmodel.horizon_collect import now
from tdmodel.horizon_metrics import check, read
from tdmodel.trajectory_collect import file_sha, write_json
from tdmodel.transfer_cost import replay_costs, dense_deploy
from tdmodel.transfer_metrics import evaluate, WEIGHTS


def slots(ids,rows):
    rates=sorted(set(rows[i]["lr"] for i in ids))
    pairs={(rates.index(rows[i]["lr"]),rows[i]["schedule"]):i for i in ids}
    check(len(ids)==6 and len(rates)==3 and len(pairs)==6 and set(s for _,s in pairs)=={"flat","cosine"},
          "Require three matched pairs")
    return pairs


def optimize(ids,scenarios):
    """Score all 63 nonempty subsets on the historical shifts before observing new losses."""
    ids=sorted(ids)
    check(len(ids)==6 and len(scenarios)==4 and all(set(s)==set(ids) for s in scenarios),"Incomplete scenarios")
    def regret(keep):
        return math.fsum(min(s[i] for i in keep)-min(s.values()) for s in scenarios)/len(scenarios)
    random_one=math.fsum(regret([i]) for i in ids)/len(ids)
    check(random_one>0,"All alternatives tied")
    rows=[]
    for k in range(1,7):
        for keep in combinations(ids,k):
            r=regret(keep)
            hits=sum(min(s[i] for i in keep)==min(s.values()) for s in scenarios)
            rows.append(dict(ids=sorted(keep,key=lambda i:(regret([i]),i)),regret=r,winner_hits=hits,
                             score=.6*r/random_one+.3*(.2+.8*k/6)))
    def best(pool):
        return min(pool,key=lambda a:(a["score"],len(a["ids"]),a["ids"]))["ids"]
    methods=dict(scenario_score=best(rows),
                 scenario_cover=best([x for x in rows if x["winner_hits"]==len(scenarios)]),
                 scenario_pair=best([x for x in rows if len(x["ids"])==2]))
    return dict(expected_random_one=random_one,decisions=methods,subsets=rows,scenarios=scenarios)


def propose(report):
    issued=read(report/"issued.json")
    lock=read(report/"freeze.json")
    for p in ("replay-data.json","recalibration.json"):
        check(file_sha(REPORT/p)==lock["history"][str(REPORT/p)],"Historical drift")
    old=read(REPORT/"replay-data.json")
    prior=read(REPORT/"recalibration.json")["results"]["other_architecture"]["predictions"]["blend_half"]
    curves=issued["predictions"]["blend_half"]
    panels={}
    for p,ids in issued["panels"].items():
        target=slots(ids,issued["visible"])
        scenarios=[]
        for members in old["panels"].values():
            source=slots(members,old["runs"])
            scenarios.append({i:curves[i][-1]+old["runs"][source[k]]["loss"][-1]-prior[source[k]][-1]
                              for k,i in target.items()})
        panels[p]=optimize(ids,scenarios)
    return dict(panels=panels,code=file_sha(__file__),issued=file_sha(report/"issued.json"),
          note="Exploratory. Designed during live execution before inspecting any target suffix. Match rate rank and "
               "schedule. Four donor panels supply joint residuals. Use update fraction for GPU fraction at decision "
               "time. Shared proposal token cost is constant. Score actual costs on the sealed primary denominator.")


def score(root,report):
    issued=read(report/"issued.json")
    decisions=read(report/"scenarios.json")
    check({**propose(report),"created":decisions["created"]}==decisions,"Scenario drift")
    replay=read(report/"replay-data.json")
    gate=read(report/"gate.json")
    choices={m:gate["choices"][m] for m in ("full","qwen_all","uncertain2","blend_half_2","current_cosine_2")}
    for p,d in decisions["panels"].items():
        for m,ids in d["decisions"].items():
            choices.setdefault(m,{})[p]=ids
    prefix,suffix={},{}
    for rid in issued["visible"]:
        x=replay["endpoint_and_updates"][rid]
        h=x["row"]["steps"]
        prefix[rid]=dict(gpu_s=x["prefix_gpu_s"],updates=h//5)
        suffix[rid]=dict(gpu_s=x["suffix_gpu_s"],updates=4*h//5)
    panels=issued["panels"]
    proposal={p:read(root/"proposal"/(p+".json")) for p in panels}
    ranking={"qwen_all":{p:[read(path) for path in sorted((root/"ranking").glob(p+"-qwen_all-*.json"))] for p in panels}}
    c=replay_costs(panels,choices,prefix,suffix,proposal,ranking)
    truth={i:y[-1] for i,y in replay["truth"].items()}
    out=evaluate(panels,truth,choices,c)
    out["dense"]=dense_deploy(panels,choices,truth,replay["dense"])
    write_json(report/"scenario-scores.json",out)


if __name__=="__main__":
    folder=Path(sys.argv[1])
    if sys.argv[2:]==["seal"]:
        write_json(folder/"scenarios.json",dict(created=now(),**propose(folder)))
    elif len(sys.argv)==3:
        score(Path(sys.argv[2]),folder)
    else:
        raise ValueError("Expected report directory and seal or run directory")

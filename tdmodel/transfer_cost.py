"""Replay screening choices using the observed costs, without inflating concurrent GPU work."""
from __future__ import annotations

import math

from .horizon_metrics import check
from .transfer_metrics import evaluate

STAGED={"staged_current":"current_3","staged_hybrid":"blend_half_3"}
DIRECT=("default","design_qwen","design_draw")


def allocation(wave, runs):
    """Distribute an entire measured wall span over the records that consumed it."""
    times={i:r["elapsed_s"] for i,r in runs.items()}
    check(wave["seconds"]>0 and wave["devices"]==2 and all(t>0 and math.isfinite(t) for t in times.values()),
          "Invalid wave")
    check(set(i for batch in wave["work"] for i in batch)==times.keys() and
          sum(map(len,wave["work"]))==len(times),"Wave membership")
    return {i:{**runs[i],"gpu_s":wave["devices"]*wave["seconds"]*t/sum(times.values())}
            for i,t in times.items()}


def staged_choices(panels,choices,truth):
    # The 50% value is index ten on a zero-based 5% grid. No later point enters the choice.
    staged={}
    for rule,first in STAGED.items():
        staged[rule]={}
        for p in panels:
            ids=choices[first][p]
            check(len(set(ids))==3,"Expected staged trio")
            staged[rule][p]=[min(ids,key=lambda i:(truth[i][10],i))]
    return {**choices,**staged}


def cost_for(prefix,suffix,selected,calls,mid=()):
    """Pay 20% for all supplied prefixes, 30% more for mid-only and 80% more for finishers."""
    check(set(selected)<=prefix.keys() and set(mid)<=prefix.keys() and prefix.keys()==suffix.keys(),"Bad eligibility")
    check(not mid or set(selected)<=set(mid),"Finalist not promoted")
    parts=[(x,1.) for x in prefix.values()]+[(suffix[i],1.) for i in selected]
    parts.extend((suffix[i],.375) for i in mid if i not in selected)
    updates=sum(x["updates"]*ratio for x,ratio in parts)
    check(updates==int(updates),"Fractional updates")
    return dict(updates=int(updates),training_tokens=int(updates)*512,
                gpu_s=math.fsum([x["gpu_s"]*ratio for x,ratio in parts]+[x["gpu_s"] for x in calls]),
                input_tokens=sum(x["input_tokens"] for x in calls),output_tokens=sum(x["output_tokens"] for x in calls))


def replay_costs(panels,choices,prefix,suffix,proposals,rankings,*,include_proposal=True):
    costs={}
    for policy,selected in choices.items():
        arm=policy.removesuffix("_2")
        check(not policy.startswith("qwen_") or arm in rankings,"Missing queries")
        costs[policy]={}
        for p,members in panels.items():
            ids=selected[p] if policy in DIRECT else members
            mid=choices[STAGED[policy]][p] if policy in STAGED else []
            calls=list(rankings[arm][p]) if arm in rankings else []
            if include_proposal and policy!="default":
                calls.append(proposals[p])
            costs[policy][p]=cost_for({i:prefix[i] for i in ids},{i:suffix[i] for i in ids},selected[p],calls,mid)
    return costs


def dense_deploy(panels,choices,primary,dense):
    """Evaluate the actual primary-based deployment on dense validation with no oracle reselection."""
    out={}
    for policy,groups in choices.items():
        rows={}
        for panel,ids in panels.items():
            chosen=min(groups[panel],key=lambda i:(primary[i],i))
            oracle=min(dense[i] for i in ids)
            regret=dense[chosen]-oracle
            rows[panel]=dict(chosen=chosen,loss=dense[chosen],regret_nats=regret,relative_ppl_excess=math.expm1(regret),
                selected_winner=dense[chosen]==oracle,retained_winner=any(dense[i]==oracle for i in groups[panel]))
        out[policy]=dict(per_panel=rows,macro={k:math.fsum(row[k] for row in rows.values())/len(rows) for k in
                         ("relative_ppl_excess","regret_nats","selected_winner","retained_winner")})
    return out


def compare_designers(gate,primary,dense,prefix,suffix,proposals):
    """Two complete trials, default plus a suggestion. Give identical budgets to all designers."""
    groups=gate["proposals"]
    choices={m:{} for m in ("bayes","uniform","design_qwen","design_draw")}
    panels={}
    for panel,p in groups.items():
        for m in choices:
            if m in p:
                choices[m][panel]=[p[m]["row"]["run_id"],panel+"2"]
            else:
                choices[m][panel]=gate["choices"][m][panel]
        panels[panel]=sorted(set(i for m in choices for i in choices[m][panel]))
    choices["full"]=panels
    costs={}
    for m,groups in choices.items():
        costs[m]={}
        for p,ids in groups.items():
            calls=[proposals[p]] if m in ("design_qwen","design_draw","full") else []
            costs[m][p]=cost_for({i:prefix[i] for i in ids},{i:suffix[i] for i in ids},ids,calls)
    costs["qwen_all"]=costs["design_qwen"]
    target={i:primary[i] for ids in panels.values() for i in ids}
    scores=evaluate(panels,target,choices,costs)
    scores["normalization_references"]["token_policy"]="design_qwen (proposal only)"
    scores["definitions"]["score"]="Same weights as screening, normalized only within the proposal set. Token reference is one proposal."
    scores["dense_deployment"]=dense_deploy(panels,choices,primary,dense)
    scores["standalone_suggestion"]={m:{p:dict(id=ids[0],loss=primary[ids[0]],default=primary[ids[1]],
                                  gain=primary[ids[1]]-primary[ids[0]],dense_gain=dense[ids[1]]-dense[ids[0]])
                                  for p,ids in groups.items()} for m,groups in choices.items() if m!="full"}
    return scores

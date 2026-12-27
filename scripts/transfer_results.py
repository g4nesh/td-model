"""Score the immutable prospective study and the two-trial proposal experiment offline."""
from collections import defaultdict
import math
from pathlib import Path
import sys

from scripts.transfer_audit import verified
from scripts.transfer_quality import assess
from tdmodel.horizon_metrics import check
from tdmodel.trajectory_collect import write_json
from tdmodel.transfer_cost import compare_designers, dense_deploy, replay_costs, staged_choices
from tdmodel.transfer_metrics import evaluate, WEIGHTS


def usage(records):
    return {key:sum(x[key] for x in records) for key in ("input_tokens","output_tokens","gpu_s")} | {
        "llm_tokens":sum(x["input_tokens"]+x["output_tokens"] for x in records),"calls":len(records)}


def stratify(issued,truth,suffix):
    groups=defaultdict(list)
    for i in truth:
        r=suffix[i]["row"]
        for name in ("steps","architecture","dataset","schedule"):
            groups[name+"="+str(r[name])].append(i)
        groups[r["architecture"]+"/"+r["schedule"]].append(i)
    results={}
    for key,ids in groups.items():
        results[key]={}
        for m,curves in issued["predictions"].items():
            errors=[[p-y for p,y in zip(curves[i],truth[i][5:])] for i in ids]
            results[key][m]=dict(n=len(ids),ids=ids,
                trajectory_mae=sum(abs(x) for row in errors for x in row)/(len(ids)*16),
                endpoint_mae=sum(abs(row[-1]) for row in errors)/len(ids),
                bias=sum(row[-1] for row in errors)/len(ids))
    return results


def summary(scores):
    short={}
    for policy,rec in scores["policies"].items():
        m=rec["macro"]
        short[policy]=dict(winners=sum(x["quality"]["winner_retention"] for x in rec["per_panel"].values()),
             regret=m["quality"]["best_regret_nats"],relative_ppl=m["quality"]["best_relative_ppl_excess"],
             random_k_regret=m["random_same_k"]["best_regret_nats"],gpu_saved=rec["total_savings_vs_full"]["gpu_s"]["fraction"],
             scores={k:m["tradeoff_scores"][k]["value"] for k in WEIGHTS},**rec["totals"])
    return short


def compute(issued,gate,prefix,suffix,dense,proposals,rankings):
    panels=issued["panels"]
    truth={i:suffix[i]["loss"] for i in issued["visible"]}
    final={i:y[-1] for i,y in truth.items()}
    scores=assess(issued,truth,gate["llm"])
    scores["slices"]=stratify(issued,truth,suffix)
    # The two proposal rules have a separate comparison set, with actual GP and uniform alternatives.
    choices=staged_choices(panels,{m:v for m,v in gate["choices"].items() if not m.startswith("design_")},truth)
    cost=replay_costs(panels,choices,prefix,suffix,proposals,rankings)
    main=evaluate(panels,final,choices,cost)
    given=evaluate(panels,final,choices,replay_costs(panels,choices,prefix,suffix,proposals,rankings,include_proposal=False))
    d={i:r["loss"] for i,r in dense.items()}
    dd=dense_deploy(panels,choices,final,d)
    designers=compare_designers(gate,{i:x["loss"][-1] for i,x in suffix.items()},d,prefix,suffix,proposals)
    ranking={a:usage([x for calls in groups.values() for x in calls]) for a,groups in rankings.items()}
    live=main["policies"]["uncertain2"]["totals"]
    base=main["policies"]["full"]["totals"]
    check(live["updates"]*15==base["updates"]*7,"Wrong two-finalist budget")
    check(main["policies"]["qwen_short"]["totals"]["updates"]==main["policies"]["qwen_all"]["totals"]["updates"],
          "Matched final counts required")
    by_cost=dict(proposal=usage(list(proposals.values())),ranking=ranking,primary=summary(main),given_pool=summary(given),
                 dense_deployment=dd,proposal_only=summary(designers))
    replay=dict(issued=issued,truth=truth,dense={i:d[i] for i in truth},llm=gate["llm"],
                endpoint_and_updates={i:dict(row=x["row"],primary=x["loss"][-1],dense=d[i],
                  prefix_gpu_s=prefix[i]["gpu_s"],suffix_gpu_s=x["gpu_s"]) for i,x in suffix.items()})
    return {"forecasts":scores,"search":main,"given-pool":given,"designers":designers,"comparison":by_cost,"replay-data":replay}


def produce(root,report):
    issued,gate,prefix,suffix,dense,proposals,rankings,audit=verified(root,report)
    out=compute(issued,gate,prefix,suffix,dense,proposals,rankings)
    for key,stages in (("uncertain2",("prefix","live")),("full",("prefix","live","audit1","audit2"))):
        observed=2*sum(audit["waves"][s]["seconds"] for s in stages)
        check(math.isclose(observed,out["comparison"]["given_pool"][key]["gpu_s"]),"Allocation drift")
    for k,v in {**out,"audit":audit}.items():
        write_json(report/(k+".json"),v)
    print("Complete",audit["files_verified"],"files",audit["training_tokens"],"training byte targets")


if __name__=="__main__":
    produce(Path(sys.argv[1]),Path(sys.argv[2]))

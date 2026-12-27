"""Replay from all verified checkpoints and receipts. Never fit on new endpoints."""
from collections import Counter
import json
from math import isclose
from pathlib import Path
from statistics import mean
import sys

from scripts import gap_audit, gap_dashboard
from tdmodel import gap_pairs, gap_cost, gap_accuracy
from tdmodel.horizon_metrics import check, read


def dump(report, name, obj):
    with (report/(name+".json")).open("x") as out:
        json.dump(obj,out,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(",",":"))
        out.write("\n")


def votes(root, plan, gate, truth, dense):
    details = {}
    for arm in ("raw", "advice", "design"):
        rows = {}
        mass = []
        by_letter = Counter()
        for p, ids in plan["panels"].items():
            records = [r for r in read(root/"qwen"/(p+".json"))["records"] if r["query"]["arm"] == arm]
            winners = []
            for r in records:
                letter = r["response"]
                by_letter[letter] += 1
                mass.append(r["letter_mass"])
                winners.append(r["query"]["ids"]["ABCD".index(letter)])
            ordered = sorted(ids,key=lambda i:(-gate["scores"][arm][i],i))
            top = ordered[0]
            rows[p] = dict(winners=winners, top=top, consistent=len(set(winners))==1,
                           gap=gate["scores"][arm][top]-gate["scores"][arm][ordered[1]],
                           probability=gate["scores"][arm][top], correct=truth[top]==min(truth[i] for i in ids))
        details[arm] = dict(panels=rows, unanimous=sum(r["consistent"] for r in rows.values()),
                            letter_counts=dict(by_letter), mean_option_mass=mean(mass), min_option_mass=min(mass),
                            mean_top_probability=mean(r["probability"] for r in rows.values()),
                            mean_top_margin=mean(r["gap"] for r in rows.values()))
    menus = {}
    for p,ids in plan["panels"].items():
        a = min(ids,key=truth.get)
        b = min(ids,key=dense.get)
        menus[p] = dict(fixed=a,dense=b,same=a==b,spread=max(truth[i] for i in ids)-truth[a])
    def counts(key):
        return dict(Counter(f'{plan["rows"][r[key]]["schedule"]} {plan["rows"][r[key]]["lr"]}' for r in menus.values()))
    return dict(arms=details, winners=menus, fixed_winner_recipe=counts("fixed"),
                dense_winner_recipe=counts("dense"), changed_winners=sum(not r["same"] for r in menus.values()),
                note="Each hard vote is the largest letter probability. Ranking averages probabilities across four orders.")


def accounting(root, audit, gate, issued, prefix, final, dense_records):
    calls = {}
    for arm in ("raw", "advice", "design", "estimate"):
        arm_calls = [r[arm] for r in gate["usage"].values()]
        calls[arm] = {k:sum(r[k] for r in arm_calls) for k in arm_calls[0]}
    devices = [read(root/"qwen"/f"env{j}.json") for j in range(2)]
    wave_gpu = sum(w["devices"]*w["seconds"] for w in audit["waves"].values())
    deployed = sum(r["gpu_s"] for group in (prefix,final) for r in group.values())
    check(isclose(deployed,wave_gpu,rel_tol=1e-11),"Different wave allocation")
    starts = [gap_audit.stamp(d["started"]) for d in dense_records.values()]
    ends = [gap_audit.stamp(d["completed"]) for d in dense_records.values()]
    first = gap_audit.stamp(audit["waves"]["prefix"]["created"])
    span = (max(ends)-first).total_seconds()
    return dict(
        training_wave_gpu_s=wave_gpu, training_wave_wall_s=wave_gpu/2,
        training_wave_usd=wave_gpu*gap_cost.PAIR_HOURLY/7200,
        training_updates=sum(r["updates"] for group in (prefix,final) for r in group.values()),
        training_targets=sum(r["targets"] for group in (prefix,final) for r in group.values()),
        fixed_eval_targets=2*8192*21*len(final), dense_targets=sum(d["count"] for d in dense_records.values()),
        dense_span_s=(max(ends)-min(starts)).total_seconds(), prefix_through_audit_s=span,
        prefix_through_audit_usd=span*gap_cost.PAIR_HOURLY/3600, scenario_pair_usd_per_h=gap_cost.PAIR_HOURLY,
        qwen_load_and_warmup=devices, qwen_warm_queries=calls, forecast_cpu=issued["cpu"],
        note="Wall span includes gate checks, query and handoff gaps. USD is a two-GPU scenario, not an invoice. "
             "Training waves include fixed measurements. The dense check restores and repeats the terminal fixed measurements separately. "
             "No numerical or CPU overhead is counted as GPU time. Historical prediction time covers the full fitted family.")


def score(plan, gate, issued, final, dense, prefix, *, reuse=False):
    panels, rows = plan["panels"], plan["rows"]
    truth = {i:r["validation"][-1] for i,r in final.items()}
    data = dict(panels=panels, rows=rows, rankings=gate["rankings"], dense=dense,
                validation={i:r["validation"] for i,r in final.items()}, train={i:r["train"] for i,r in final.items()},
                forecasts=issued["forecasts"], raw=gate["scores"]["raw"], usage=gate["usage"])
    prepared = gap_dashboard.prepare(data)
    out = {}
    for k in (1,2):
        paired = gap_pairs.analyze(panels,rows,gate["rankings"],truth,dense,k,reuse=reuse)
        costs = gap_cost.analyze(panels,rows,gate,prefix,final,truth,k)
        for m, stats in paired["methods"].items():
            rec = costs["methods"][m]
            for a,b in (("loss","method_loss"),("regret","method_regret_nats"),
                        ("retained","method_retained_winner"),("excess_ppl","method_ppl_penalty")):
                check(isclose(rec[a],stats["quality"][b],abs_tol=1e-13),"Selection mismatch")
            for metric,section in (("validation","paired"),("dense","dense")):
                delta = gap_dashboard.comparison(prepared,a=m,k=k,metric=metric)["mean"]
                check(isclose(delta,stats[section]["mean_delta_nats"],abs_tol=1e-13),"Dashboard disagrees")
        out[f"paired-{k}"] = paired
        out[f"cost-{k}"] = costs
    out["forecast-accuracy"] = gap_accuracy.analyze(issued,gate,data["train"],data["validation"],dense)
    out["trajectories"] = dict(train=data["train"],validation=data["validation"],dense=dense)
    return out, gap_dashboard.render(data)


def main(root, report):
    reuse = root.name == "gap-reuse-2026-12-27"
    audit, plan, gate, issued, prefix, final, dense_records = gap_audit.verified(root,report)
    dense = {i:d["loss"] for i,d in dense_records.items()}
    truth = {i:r["validation"][-1] for i,r in final.items()}
    outputs, page = score(plan, gate, issued, final, dense, prefix, reuse=reuse)
    outputs["execution"] = accounting(root,audit,gate,issued,prefix,final,dense_records)
    outputs["choices"] = votes(root,plan,gate,truth,dense)
    outputs["audit"] = audit
    for name,obj in outputs.items():
        dump(report,name,obj)
    with (report/"explorer.html").open("x") as out:
        out.write(page)
    print(audit["status"], audit["completed"], outputs["paired-1"]["methods"]["primary"]["paired"])


if __name__ == "__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))

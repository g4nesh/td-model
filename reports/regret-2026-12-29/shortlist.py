"""Retrospective shortlist comparison. Run from the root with PYTHONPATH=.

Requires the archived candidate bank. No training, fitting, or changes to
the locked evaluation. Report fresh-seed scores only for choices that had
already been retrained in that evaluation.
"""
import math
from collections import Counter
from statistics import mean
import numpy as np

from scripts import regret_queue as study, regret_policy as policy
from scripts.scale_plan import read, check, file_sha


def plan_three(context, model):
    """Select one recipe in each reuse pair without access to any curve."""
    exposure = policy.FULL / context["train_bytes"]
    start = int(exposure < 32)
    kept = []
    for j in (0, 4, 8):
        i = j + start
        rows = []
        for cfg in context["configs"][i:i+2]:
            lr, wd, batch = cfg["lr"], cfg["wd"], cfg["batch"]
            steps = policy.FULL // (batch*64)
            rows.append([math.log(lr*1000), math.log(exposure), math.log(context["width"]),
                         math.log(batch), float(cfg["optimizer"] == "adamw"),
                         math.log1p(10000*wd), lr*steps*wd])
        z = (np.array(rows) - model["center"][:7]) / model["scale"][:7]
        a, b = policy.est._design(z)
        delta = float((b-a) @ model["plan"])
        kept.append(i + int(round(delta, 8) < 0))
    return kept


def replay():
    binding = study.verify()
    root = study.ROOT
    seal = read(root/"sealed.json")
    sealed = file_sha(root/"sealed.json")
    verified = read(root/"verified.json")
    check(binding == seal["binding"] and sealed == verified["sealed"], "Bad study binding")
    for key, context in study.ITEMS.items():
        shortlist = plan_three(context, policy.model())
        bank = [study.load(context, i, False, binding) for i in range(12)]
        acts = read(root/"actions"/(key+".json"))
        check(policy.lm.digest([bank, acts]) == seal["hashes"][key], "Changed bank or actions")
        def final(i):
            return bank[i]["validation"][-1]

        # Only these three complete outcomes determine the static choice.
        winner = min(shortlist, key=final)
        reuse = acts["reuse_32"]
        screened = acts["reuse_cost"]
        check([v >= 60 for v in screened["seen"]] == [v == 100 for v in reuse["seen"]],
              "Reuse pair mismatch")
        rescored, last = [], []
        for gate in screened["gates"]:
            ids = gate["pair"]
            pair = [dict(**{k:bank[i]["row"][k] for k in policy.est._FIELDS},
                         **{k:[round(x, 5) for x in bank[i][k][:13]] for k in ("train","validation")})
                    for i in ids]
            scores = policy.est.predict(policy.model(), pair)
            costs = scores[policy.PRIMARY]
            rescored.append(ids[int(costs[1] > costs[0])])
            last.append(ids[int(pair[1]["validation"][-1] < pair[0]["validation"][-1])])
            static = scores["cost_plan"]
            check(ids[int(static[1] > static[0])] == shortlist[len(rescored)-1], "Plan drift")
        check(min(rescored, key=final) == screened["choice"], "Unpaid inputs changed choice")

        def test(i):
            check(i in seal["choices"][key].values(), "No deployment for this selection")
            receipt = study.load(context, i, True, sealed)
            check(policy.lm.digest(receipt) == verified["deployments"][key][str(i)],
                  "Deployment mismatch")
            return receipt["test"]

        full_best = min(range(12), key=final)
        primary = acts[policy.PRIMARY]["choice"]
        yield dict(tier=context["tier"], key=key, plan=winner, reuse=reuse["choice"],
                   dynamic=screened["choice"], current=min(last, key=final),
                   primary=primary, primary_test=test(primary), best=full_best,
                   plan_test=test(winner), reuse_test=test(reuse["choice"]),
                   dynamic_test=test(screened["choice"]), current_test=test(min(last, key=final)),
                   eliminated_at=acts[policy.PRIMARY]["seen"][full_best])


if __name__ == "__main__":
    rows = list(replay())
    for tier in ("rates", "shift"):
        group = [r for r in rows if r["tier"] == tier]
        print(tier, len(group), "global validation winner progress under hybrid + predictor",
              Counter(r["eliminated_at"] for r in group))
        for arm in ("plan", "dynamic", "current", "reuse"):
            print(arm, "test", round(mean(r[arm+"_test"] for r in group), 6),
                  "matches reuse", sum(r[arm] == r["reuse"] for r in group))
        print("plan matches dynamic", sum(r["plan"] == r["dynamic"] for r in group))
        print("plan differs from reuse", [r["key"] for r in group if r["plan"] != r["reuse"]])
        if tier == "shift":
            for r in group:
                if r["primary"] != r["reuse"]:
                    print(r["key"], "primary chose validation winner", r["primary"] == r["best"],
                          "test difference vs reuse", r["primary_test"] - r["reuse_test"])

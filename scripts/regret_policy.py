"""Choose which of the hybrid's two remaining runs to finish at 60%."""
from functools import lru_cache
import math
from pathlib import Path
import time

from scripts import regret_estimators as est, scale_policy as base
from tdmodel.horizon_metrics import check, read

FULL, lm, frozen = base.FULL, base.lm, base.frozen
MODEL = Path("reports/regret-2026-12-29/predictor.json")
PRIMARY = est.PRIMARY
# Only the final two arms also change the first cut.
EXTRA = ("lower_rate", "recent_slope", "cost_guard", "cost_vote", "reuse_cost", "qwen_cost")
METHODS = (*base.METHODS, *est.METHODS, *EXTRA)
BUNDLES = ((.075, 8, "adamw"), (.0001, 16, "adam"), (.20, 16, "adamw"),
           (.0005, 16, "adamw"))


@lru_cache(maxsize=1)
def model():
    return read(MODEL)


def configs(shift, rotation):
    if not shift:
        return base.configs(False, 0)
    # Novel intermediate rates. Identical batch and update budget within tier.
    rates = ((.00030, .00068, .00128, .00210),
             (.00050, .00096, .00165, .00300),
             (.00038, .00081, .00140, .00255))
    cfg = []
    for j, group in enumerate(rates):
        wd, batch, optimizer = BUNDLES[1+(j+rotation) % 3]
        cfg.extend(dict(lr=lr, wd=wd, batch=batch, optimizer=optimizer) for lr in group)
    return cfg


def choose(name, pair, predict):
    """Minimize the expected loss incurred by discarding the other item."""
    now = [v["validation"][-1] for v in pair]
    current = min(range(2), key=lambda i: (now[i], i))
    if name == "lower_rate":
        return 0, None
    if name == "recent_slope":
        return min(range(2), key=lambda i: (3*now[i]-2*pair[i]["validation"][8], i)), None
    costs = predict(model(), pair)
    scores = list(map(float, costs[name if name in est.METHODS else PRIMARY]))
    check(len(scores) == 2 and all(math.isfinite(v) and v >= 0 for v in scores), "Bad costs")
    chosen = max(range(2), key=lambda i: (scores[i], -i))
    if name == "cost_guard" and abs(scores[0]-scores[1]) < .01:
        chosen = current
    if name == "cost_vote":
        chosen = int(sum(c[1] > c[0] for c in costs.values()) > len(costs)/2)
    return chosen, scores


def action(name, row, cfg, peek, selector, call, predict=est.predict):
    """The decision routine cannot see the full bank or any unpurchased outcome."""
    wins, gates = {}, []
    for j in base.GROUPS:
        group = cfg[j:j+4]
        traces = [peek(i, 20) for i in range(j, j+4)]
        if name == "qwen_cost":
            order = base.rank(row, group, traces, call)
        elif name == "reuse_cost":
            start = int(FULL < 32 * row["train_bytes"])
            order = [start, start+1]
        else:
            inputs = [base.prefix(row, c, t) for c, t in zip(group, traces, strict=True)]
            order = frozen.order("blend50", selector, inputs)
        ids = sorted(j+i for i in order[:2])
        pair = [dict(**cfg[i], width=row["width"], steps=FULL//(64*cfg[i]["batch"]),
                     train_bytes=row["train_bytes"], **peek(i, 60)) for i in ids]
        keep, scores = choose(name, pair, predict)
        i = ids[keep]
        gates.append(dict(pair=ids, keep=i, drop_cost=scores))
        wins[i] = peek(i, 100)["validation"][-1]
    return min(wins, key=lambda i: (wins[i], i)), gates


def decide(name, row, cfg, bank, selector, infer, replay=None):
    if name in base.METHODS:
        return base.decide(name, row, cfg, bank, selector, infer, replay)
    check(name in METHODS and len(cfg) == len(bank) == 12, "Bad menu")
    seen, log, calls = [0]*12, [], []
    inference = 0.

    def peek(i, pct):
        check(type(i) is int and 0 <= i < 12 and
              (seen[i], pct) in ((0, 20), (20, 60), (60, 100)), "Invalid prefix")
        seen[i] = pct
        check(sum(seen) <= 600, "Budget exhausted")
        visible = {k: [round(v, 5) for v in bank[i][k][:pct//5+1]] for k in ("train", "validation")}
        if pct == 100:
            visible["validation"][-1] = bank[i]["validation"][-1]
        log.append([i, pct, lm.digest(visible)])
        return visible

    def call(query):
        nonlocal inference
        t = time.perf_counter()
        draw = infer(query)
        inference += time.perf_counter() - t
        base.checked_draw(draw, query)
        calls.append(draw)
        return draw

    start = time.perf_counter()
    choice, gates = action(name, row, cfg, peek, selector, call)
    numeric = time.perf_counter()-start-inference if replay is None else replay["numeric_s"]
    check(math.isfinite(numeric) and numeric >= 0 and seen[choice] == 100 and sum(seen) == 600
          and all(sorted(seen[j:j+4]) == [20,20,60,100] for j in base.GROUPS), "Bad budget")
    training = sum(rec["seconds"][p//5] for rec, p in zip(bank, seen, strict=True))
    elapsed = sum(d["elapsed_s"] for d in calls)
    result = dict(name=name, choice=choice, validation=bank[choice]["validation"][-1],
                  seen=seen, observations=log, targets=6*FULL, gates=gates,
                  updates=sum(p*FULL//(100*64*c["batch"]) for p,c in zip(seen,cfg,strict=True)),
                  numeric_s=numeric, training_s=training, model_s=elapsed,
                  seconds=training+numeric+elapsed, calls=[lm.digest(d["query"]) for d in calls],
                  input_tokens=sum(d["input_tokens"] for d in calls),
                  output_tokens=sum(d["output_tokens"] for d in calls))
    if replay is not None:
        for gate, ref in zip(gates, replay["gates"], strict=True):
            if gate["drop_cost"] is not None:
                check(all(math.isclose(v,w,abs_tol=1e-7) for v,w in
                          zip(gate["drop_cost"], ref["drop_cost"], strict=True)), "Prediction drift")
                gate["drop_cost"] = ref["drop_cost"]
        check(result == replay, "Choice or charge drift: "+name)
    return result


def check_pairs(actions, row):
    check(set(actions) == set(METHODS), "Missing method")
    for name, rec in actions.items():
        check(rec["updates"] == 6*FULL//(64*row["configs"][0]["batch"])
              and rec["targets"] == 6*FULL, "Unequal training allocation")
        if name not in base.METHODS:
            ref = "qwen" if name == "qwen_cost" else "reuse_32" if name == "reuse_cost" else "blend50"
            check([v >= 60 for v in rec["seen"]] ==
                  [v >= 60 for v in actions[ref]["seen"]], "Different first gate")

"""Constrained Qwen proposals and sequential search on a shared 12-recipe menu.

Use agent_qwen.Qwen for inference and the same query-keyed receipts for
replay. The first three model calls choose the menu in the proposal block.
Every policy using that menu pays those calls, even a numerical selector.
"""
from __future__ import annotations

import math
import random
import time

from scripts import scale_kernel, scale_policy as base
from tdmodel.horizon_metrics import check

lm = base.lm
# Integer millionths of peak LR. Offsetting by 3 per group makes the three
# ladders disjoint even when their optimizer settings and choices coincide.
QUARTETS = (
    (240, 410, 650, 950),
    (310, 620, 1190, 2380),
    (440, 700, 1050, 1590),
    (560, 860, 1350, 2100),
    (770, 1130, 1780, 2900),
    (270, 820, 1640, 3290),
)


def _context(row):
    parameters = row.get("parameters") or scale_kernel.parameters(row["width"])
    return (f"Minimize final validation loss in nats per byte on {row['dataset']}. "
            f"Two-block causal byte mixer, {parameters} parameters, "
            f"{row['train_bytes']} training bytes, {base.FULL} sampled targets per fit, "
            "context 64, betas (0.9,0.95), clip norm 1, dropout 0.1, 5% warmup then "
            "cosine to 10% of peak learning rate. B is sequences per update. "
            "Adam uses coupled weight decay and AdamW uses decoupled decay. "
            "Repeated data can reverse early rankings.")


def _bundle(c):
    return c["optimizer"], c["wd"], c["batch"]


def _validate(cfg):
    check(len(cfg) == 12 and len({(_bundle(c), c["lr"]) for c in cfg}) == 12,
          "Expected 12 distinct recipes")
    for j in base.GROUPS:
        panel = cfg[j:j+4]
        opt, wd, batch = _bundle(panel[0])
        check(opt in ("adam", "adamw") and 0 <= wd < math.inf and batch in (8, 16)
              and all(_bundle(c) == (opt, wd, batch) for c in panel)
              and all(0 < c["lr"] < math.inf for c in panel)
              and all(a["lr"] < b["lr"] for a, b in zip(panel, panel[1:])),
              "Expected four increasing rates per fixed optimizer configuration")


def _pick(prompt, menu, call):
    query = base.query(prompt, menu)
    draw = call(query)
    base.checked_draw(draw, query)
    return draw["choices"][0]


def propose(row, infer, replay=None):
    """Generate a menu from metadata alone. No access to candidate losses."""
    start = time.perf_counter()
    template = row["configs"]
    _validate(template)
    spent, draws, cfg, history = 0., [], [], []

    def call(query):
        nonlocal spent
        t = time.perf_counter()
        draw = infer(query)
        spent += time.perf_counter()-t
        draws.append(draw)
        return draw

    for group, j in enumerate(base.GROUPS):
        opt, wd, batch = _bundle(template[j])
        bundle = f"{opt} wd={wd} B={batch}"
        rates = [[(v + 3*group)/1_000_000 for v in t] for t in QUARTETS]
        menu = list(range(len(rates)))
        random.Random(row["seed"] + row["train_bytes"] + 1000 + group).shuffle(menu)
        lines = [_context(row),
                 "Design a pool of three groups of four peak rates each. Only a subset "
                 "will be trained. Include promising rates and diversify across groups.",
                 *history, f"Group {group+1} of 3. Choose one quartet for {bundle}."]
        lines.extend(f"{letter} {rates[i]}" for letter, i in zip(lm.LETTERS, menu))
        chosen = rates[_pick("\n".join(lines), menu, call)]
        history.append(f"Proposed for {bundle} in group {group+1} {chosen}")
        cfg.extend(dict(lr=lr, optimizer=opt, wd=wd, batch=batch) for lr in chosen)
    _validate(cfg)
    numeric = time.perf_counter()-start-spent if replay is None else replay["numeric_s"]
    check(0 <= numeric < math.inf, "Bad proposal time")
    elapsed = sum(d["elapsed_s"] for d in draws)
    result = dict(configs=cfg, calls=[lm.digest(d["query"]) for d in draws],
                  input_tokens=sum(d["input_tokens"] for d in draws),
                  output_tokens=sum(d["output_tokens"] for d in draws),
                  numeric_s=numeric, model_s=elapsed, seconds=numeric+elapsed)
    if replay is not None:
        check(result == replay, "Proposal or charge drift")
    return result


def sequential(row, cfg, budget, observe, call, costs=None):
    """Pick one fit at a time. Only observe(index, 100) supplies labels.

    The caller logs and charges each model call and full observation. Optional
    costs are frozen, nonnegative within-group estimates from settings alone.
    """
    _validate(cfg)
    check(type(budget) is int and budget in (3, 6), "Expected three or six full fits")
    intro = [_context(row), f"Total budget {budget} full fits. Minimize the best final "
             "validation loss achieved. Balance exploration and exploitation."]
    if costs is not None:
        check(len(costs) == len(cfg) and all(0 <= x < math.inf for x in costs),
              "Expected one finite nonnegative cost per candidate")
        intro.append("A frozen model using recipe settings alone supplied drop costs. "
                     "Higher cost indicates more risk from skipping this rate within its "
                     "group. These estimates may be wrong and are not measured losses.")

    def describe(i):
        label = f"group={1+i//4} {base.label(cfg[i])}"
        return label if costs is None else f"{label} drop_cost={costs[i]:.7f}"

    completed = {}
    for rnd in range(budget):
        menu = [i for i in range(len(cfg)) if i not in completed]
        random.Random(row["seed"] + row["train_bytes"] + rnd).shuffle(menu)
        lines = [*intro, f"{budget-rnd} fits left including this one. Pick the next fit.",
                 "Completed fits and their final validation losses"]
        lines.extend(f"{describe(i)} loss={v:.5f}" for i, v in completed.items())
        lines.append("Untried choices")
        lines.extend(f"{letter} {describe(i)}" for letter, i in zip(lm.LETTERS, menu))
        i = _pick("\n".join(lines), menu, call)
        loss = observe(i, 100)
        check(0 <= loss < math.inf, "Invalid observed final loss")
        completed[i] = loss
    return min(completed, key=lambda i: (completed[i], i))


def decide(row, cfg, bank, infer, budget, costs=None, proposal=None, replay=None, *, name=None):
    """Replay a sequential search and charge each requested fit and inference.

    Verify shared proposals with propose(row, receipt, replay=proposal) once per
    context before replaying any policy. Pass costs as a zero-argument function
    to include the time taken to compute those scores inside numeric_s.
    """
    check(len(bank) == len(cfg) == 12, "Invalid candidate bank")
    if proposal is not None:
        check(cfg == proposal["configs"] and len(proposal["calls"]) == 3
              and proposal["output_tokens"] == 3 and proposal["input_tokens"] > 0
              and 0 <= proposal["numeric_s"] < math.inf and 0 < proposal["model_s"] < math.inf
              and proposal["seconds"] == proposal["numeric_s"] + proposal["model_s"],
              "Unmatched proposal or charge")
    shared = proposal or {}
    spent, draws, log, seen = 0., [], [], [0]*12

    def call(query):
        nonlocal spent
        t = time.perf_counter()
        draw = infer(query)
        spent += time.perf_counter()-t
        draws.append(draw)
        return draw

    def observe(i, pct):
        check(type(i) is int and 0 <= i < 12 and pct == 100 and seen[i] == 0
              and len(log) < budget, "Invalid or repeated fit")
        seen[i] = pct
        rec = bank[i]
        loss = rec["validation"][-1]
        log.append([i, pct, lm.digest(dict(validation=loss))])
        return loss

    if name is None:
        name = ("qwen" if costs is None else "qwen_plan") + str(budget)
    start = time.perf_counter()
    choice = sequential(row, cfg, budget, observe, call, costs() if callable(costs) else costs)
    numeric = time.perf_counter()-start-spent + shared.get("numeric_s", 0.)
    if replay is not None:
        numeric = replay["numeric_s"]
    check(shared.get("numeric_s", 0.) <= numeric < math.inf and len(draws) == len(log) == budget
          and sum(seen) == 100*budget and seen[choice] == 100, "Invalid search charge")
    training = sum(bank[i]["seconds"][-1] for i, p in enumerate(seen) if p)
    check(0 < training < math.inf, "Bad training time")
    elapsed = shared.get("model_s", 0.) + sum(d["elapsed_s"] for d in draws)
    result = dict(name=name, choice=choice, validation=bank[choice]["validation"][-1],
                  seen=seen, observations=log, targets=budget*base.FULL,
                  updates=sum(base.FULL//(64*c["batch"]) for i, c in enumerate(cfg) if seen[i]),
                  numeric_s=numeric, training_s=training, model_s=elapsed,
                  seconds=training+numeric+elapsed,
                  calls=[*shared.get("calls", []), *(lm.digest(d["query"]) for d in draws)],
                  input_tokens=shared.get("input_tokens", 0)+sum(d["input_tokens"] for d in draws),
                  output_tokens=shared.get("output_tokens", 0)+sum(d["output_tokens"] for d in draws))
    if replay is not None:
        check(result == replay, "Qwen decision or charge drift")
    return result

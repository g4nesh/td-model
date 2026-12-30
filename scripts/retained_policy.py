"""Select an observed checkpoint to keep, without an additional fit.

The callback receives a recipe index and an absolute percentage. A jump to
10% must also retain the 5% checkpoint if it was the best observed so far.
Break ties by menu index, then by the earliest checkpoint in that recipe.
"""
import math

from scripts import overnight_dev as dev, overnight_stop as stop
from tdmodel.horizon_metrics import check


NAMES = ("patience6", "wide6", "probe3pat", "tuned1", "default1", "race6")
LIMITS = dict(patience6=600, wide6=600, probe3pat=120, tuned1=100, default1=100, race6=240)
WIDE = (.0002, .00055, .00075, .0026, .00175, .0031)
DEFAULT = .00075


def decide(name, c, peek, model):
    """Return (index, percent) using only purchased observations and the frozen model."""
    check(name in NAMES, "Unknown retained policy")
    stop.base._validate(c)
    check(c["architecture"] == "swiglu" and c["menu"] == "optimizer" and
          (c["width"], c["depth"], c["steps"], c["context_length"]) == (512, 8, 1600, 64)
          and c["train_bytes"] in dev.books.TRAIN_BYTES, "Mismatched search context")
    configs = c["configs"]
    expected = {lr: (opt, wd, 32) for group, (opt, wd) in zip(dev.RATES, dev.BUNDLES, strict=True)
                for lr in group}
    check({v["lr"]: stop.base._bundle(v) for v in configs} == expected, "Mismatched optimizer menu")
    if name in ("patience6", "probe3pat", "tuned1"):
        # Match on architecture family and exposure. Do not refit at the new scale.
        cell = stop.learn._match(c, stop.learn._canonical(c), model)
        check(cell["architecture"] == c["architecture"] and
              cell["exposure"] == stop.base._targets(c, configs[0])/c["train_bytes"],
              "Missing historical cell")
        return stop.decide(name, c, peek, model)

    ids = {v["lr"]: i for i, v in enumerate(configs)}
    pool = [ids[r] for r in ((DEFAULT,) if name == "default1" else WIDE)]
    seen, curves = [0]*12, {}

    def request(i, pct):
        check(pct in stop.GRID and seen[i] < pct and sum(seen)+pct-seen[i] <= LIMITS[name],
              "Invalid checkpoint request or excess work")
        trace = peek(i, pct)
        check(all(len(trace[k]) == 1+pct//5 and all(0 <= x < math.inf for x in trace[k])
                  for k in ("train", "validation")), "Invalid measurement prefix")
        curve = list(trace["validation"])
        check(i not in curves or curves[i] == curve[:1+seen[i]//5], "Changed validation prefix")
        seen[i], curves[i] = pct, curve
        return curve[-1]

    if name == "race6":
        # Promote exactly the two lowest 10% losses and resume their live states.
        ranked = sorted((request(i, 10), i) for i in pool)
        pool = [i for _, i in ranked[:2]]

    for i in pool:
        best, misses = math.inf, 0
        for pct in stop.GRID:
            loss = curves[i][pct//5] if seen[i] >= pct else request(i, pct)
            if loss < best:
                best, misses = loss, 0
            else:
                misses += 1
                if misses == 2:
                    break

    # Even an eliminated candidate may have won at a checkpoint before 10%.
    _, choice, pct = min((v, i, j*5) for i, curve in curves.items() for j, v in enumerate(curve[1:], 1))
    return choice, pct

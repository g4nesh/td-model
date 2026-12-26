"""Transport historical curves in cumulative LR, then test small deviations at 5%."""
import numpy as np
from scipy.interpolate import PchipInterpolator

from .trajectory_gaps import transform

QUERY = np.arange(2, 21)/20
GRID = np.r_[.01, .025, .05, QUERY]


def exposure(steps, schedule, power=1.):
    """Cumulative number of equivalent peak-rate updates."""
    t = np.arange(1, steps+1)/steps
    after = (t-.05)/.95
    tail = {"cosine": .55+.45*np.cos(np.pi*after), "flat": np.ones(steps),
            "linear": 1-.9*after}[schedule]
    rates = np.where(t <= .05, t/.05, tail)
    return np.cumsum(rates**power)[np.rint(steps*GRID).astype(int)-1]


def projected(source_t, y, target_t):
    # Interpolate in log time. Continue the final half's mean slope with a
    # t^(-1/2) tail rather than running a cubic past its last knot.
    z = PchipInterpolator(np.log(source_t), y)(np.log(np.clip(target_t, source_t[0], source_t[-1])))
    late = target_t > source_t[-1]
    x = (source_t[-11:]/source_t[-1])**(-.5)
    slope = max(0., float(np.polyfit(x, y[-11:], 1)[0]))
    z[late] = y[-1] + slope*((target_t[late]/source_t[-1])**(-.5)-1.)
    return z


def aggregate(rows, n, schedule, vector):
    subset = [r for r in rows if r["steps"] == n and r["schedule"] == schedule]
    rates = sorted({r["lr"] for r in subset})
    values = np.array([np.mean([vector(r) for r in subset if r["lr"] == lr], 0) for lr in rates])
    return PchipInterpolator(np.log(rates), values, axis=0, extrapolate=False)


def deviation_fit(rows):
    """Fit only on within-rate, within-duration, within-schedule deviations."""
    keys = sorted(rows[0]["state"])
    fields = {"loss": [k for k in keys if k.startswith("loss_") and k != "loss_mean"],
              "update": [k for k in keys if k.startswith(("grad_", "adam_"))]}
    def blocks(row):
        return {"prefix": np.asarray(row["prefix"]), **{k: np.array([row["state"][f] for f in v])
                                                        for k, v in fields.items()}}
    data, y = [], []
    for r in rows:
        ref = [s for s in rows if all(s[k] == r[k] for k in ("lr", "steps", "schedule")) and
               s["recipe"] != r["recipe"]]
        if not ref:
            raise ValueError("Missing independent donor")
        ref_x = [blocks(s) for s in ref]
        data.append({"blocks": {k: v - np.mean([s[k] for s in ref_x], axis=0) for k, v in blocks(r).items()}})
        y.append(r["future"] - np.mean([s["future"] for s in ref], axis=0))
    models = {}
    for method in ("prefix", "full"):
        x, params = transform(data, method)
        weights = np.linalg.solve(x.T @ x + .1*len(x)*np.eye(x.shape[1]), x.T @ y)
        models[method] = {"transforms": params, "weights": weights.tolist()}
    return models, fields, blocks


def forecast(train, targets):
    if any("future" in r for r in targets):
        raise ValueError("Future supplied to prediction")
    old = [r for r in train if r["steps"] <= 400]
    models, fields, blocks = deviation_fit(old)
    interpolate = {}
    for n in (400, 600):
        for s in ("flat", "cosine"):
            interpolate[n, s] = aggregate(train, n, s, lambda r: r["prefix"][1:] + r["future"])
    context = {k: aggregate(old, 400, "flat", lambda r: blocks(r)[k]) for k in ("prefix", "loss", "update")}
    predictions = {}
    for r in targets:
        lr, n, s = r["lr"], r["steps"], r["schedule"]
        def curve(budget, schedule):
            return interpolate[budget, schedule](np.log(lr))
        source = "flat" if s == "flat" else "cosine"
        match = curve(400, source)
        lookup = match[3:]
        clamped = np.interp(n*QUERY, 400*GRID, match)
        def dose(budget, power=1.):
            if n == 400:
                return lookup
            return projected(exposure(budget, "flat", power), curve(budget, "flat"),
                             exposure(n, s, power)[3:])
        anchor = dose(400)
        calibrated = .5*(anchor + dose(600))
        # Compare visible state to an equivalent 400-step warmup. Hold the
        # rate within historical support and bound each scaled departure.
        expected = np.log(np.clip(lr*(n/400), min(a["lr"] for a in old), max(a["lr"] for a in old)))
        deviation = {"blocks": {k: v - context[k](expected) for k, v in blocks(r).items()}}
        corrections = {}
        for method, model in models.items():
            params = model["transforms"]
            x = transform([deviation], method, params)[0][0]
            cap = np.concatenate([np.full(v["width"], 2/np.sqrt(v["width"])) for v in params.values()])
            corrections[method] = np.clip(x, -cap, cap) @ model["weights"]
        full = corrections["full"]
        limited = np.where(QUERY == .1, full, 0.)
        taper = np.exp(-(QUERY-.1)/.1)
        arms = {"lookup": lookup, "time_interp": clamped, "anchor": anchor, "anchor_600": calibrated,
                "sqrt_exposure": dose(400, .5), "anchor_prefix": anchor+corrections["prefix"],
                "anchor_state": anchor+full, "anchor_first": anchor+limited,
                "anchor_decay": anchor+taper*full, "calibrated_first": calibrated+limited}
        for name, values in arms.items():
            predictions.setdefault(name, {})[r["run_id"]] = values.tolist()
    return predictions, {"state_fields": fields, "models": models, "features": list(context),
                         "tail_exponent": -.5, "state_clip_rms": 2, "decay_constant": .1,
                         "curve_knots": {f"{k[0]}-{k[1]}": {"x": f.x.tolist(), "c": f.c.tolist()}
                                         for k, f in interpolate.items()}}

"""Matched inference for the confirmation works in the Transformer pilot.

Within each claim all primary references must pass every endpoint. The
grid and additional candidates are descriptive by default. The original
one-sided 97.5% t limit reserves half the 5% error rate for each of two
menus. For 23 degrees of freedom the same critical value gives an ordinary
two-sided 95% interval. The separate family gate uses one-sided 98.75%
limits for four claims (fixed and selected horizons in each menu).

Lower loss is better. Delta = candidate minus reference. Resource tests
compare paired *totals*, including one fresh deployment, with half the
reference total. Positive savings denote lower cost. Their point estimates
are ratios of summed costs, never means of per-work ratios. Dollar values
allocate the two-device hourly rate per device-second and exclude idle time.
"""
from __future__ import annotations

from collections import defaultdict
import math
from statistics import fmean, stdev

import numpy as np

from tdmodel.horizon_metrics import check


WORKS, T23 = 24, 2.06865761
FAMILY_T23 = 2.397875064657099
SEED, DRAWS = 123041, 20_000
USD_PER_SECOND = 4.39 / 7200
MARGIN = .005
PRIMARY = ("reuse6", "gp6")
CONTROLS = (*PRIMARY, "grid6")
DIRECT = ("budget1", "direct")
MEASURES = ("test_loss", "search_s", "deployment_s", "search_targets", "deployment_targets")
TOTALS = ("test_loss", "total_s", "total_targets")


def _panels(rows, controls):
    """Index matched trials and prevent changing the sample by policy."""
    menus = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        menu, name = r["menu"], r["name"]
        key = r["dataset"], r["architecture"], r["seed"]
        check(isinstance(key[0], str) and key[0] and key[1] in ("gelu", "swiglu")
              and type(key[2]) is int and isinstance(name, str) and name, "Invalid search identity")
        check(type(r["choice"]) is int and 0 <= r["choice"] < 12, "Invalid recipe index")
        check(all(math.isfinite(r[k]) and (r[k] > 0 or
                  (name in DIRECT and k in ("search_s", "search_targets") and r[k] == 0)) for k in MEASURES)
              and all(int(r[k]) == r[k] for k in MEASURES[-2:]), "Invalid measurement")
        if name in CONTROLS:
            check(r["search_targets"] == 6*r["deployment_targets"], "Expected six full control fits")
        cell = menus[menu][key]
        check(name not in cell, "Duplicate trial")
        cell[name] = r
    check(set(menus) == {"rate", "optimizer"}, "Expected both search menus")
    books = sorted({b for cells in menus.values() for b, _, _ in cells})
    check(len(books) == WORKS, "Expected 24 confirmation works")
    for menu, cells in sorted(menus.items()):
        names = set.union(*(set(cell) for cell in cells.values()))
        check(set(controls) < names, "Missing comparator or candidate")
        fixed = names if set(controls) == set(CONTROLS) else names.intersection(CONTROLS)
        per_arch = defaultdict(int)
        by_book = defaultdict(list)
        for key, cell in sorted(cells.items()):
            check(cell.keys() == names, "Unmatched search context")
            check(len({cell[n]["deployment_targets"] for n in fixed}) <= 1, "Unequal deployment horizons")
            per_arch[key[:2]] += 1
            by_book[key[0]].append(cell)
        counts = {per_arch[b, arch] for b in books for arch in ("gelu", "swiglu")}
        check(len(counts) == 1 and 0 not in counts, "Unbalanced works, architectures or seeds")
        yield menu, sorted(names), [by_book[b] for b in books]


def _measure(groups, name, samples):
    """Average repeated seeds and architectures within each work first."""
    values = {k: np.asarray([fmean(c[name][k] for c in group) for group in groups])
              for k in MEASURES}
    for suffix in ("s", "targets"):
        values["total_"+suffix] = values["search_"+suffix] + values["deployment_"+suffix]
    summary = {k: fmean(v) for k, v in values.items()}
    summary.update(works=WORKS, contexts=sum(map(len, groups)), usd=summary["total_s"]*USD_PER_SECOND)
    draws = {k: values[k][samples].mean(axis=1) for k in TOTALS}
    return summary, values, draws


def _bounds(values):
    mean = fmean(values)
    se = stdev(values) / math.sqrt(WORKS)
    width = T23 * se
    return mean, [mean-width, mean+width], mean + FAMILY_T23 * se


def _interval(draws):
    return np.quantile(draws, (.025, .975)).tolist()


def _compare(candidate, control, same_choice):
    _, x, a = candidate
    _, y, b = control
    delta = x["test_loss"] - y["test_loss"]
    mean, ci, upper = _bounds(delta)
    boot = dict(seed=SEED, draws=DRAWS, test_ci95=_interval(a["test_loss"]-b["test_loss"]))
    boot["test_upper"] = boot["test_ci95"][1]
    out = dict(test_delta=mean, test_ci95=ci, test_upper=ci[1], family_test_upper=upper,
               pass_loss=ci[1] < MARGIN, zero_margin=ci[1] <= 0.,
               wins=int((delta < 0).sum()), ties=int((delta == 0).sum()),
               losses=int((delta > 0).sum()), same_choice=same_choice, bootstrap=boot)
    for label, key in (("seconds", "total_s"), ("targets", "total_targets")):
        gap, limits, upper = _bounds(x[key]-.5*y[key])
        out[label+"_saving"] = 1 - math.fsum(x[key])/math.fsum(y[key])
        out[label+"_half_delta"] = gap
        out[label+"_half_ci95"] = limits
        out[label+"_half_upper"] = limits[1]
        out["family_"+label+"_upper"] = upper
        out["pass_"+label] = limits[1] <= 0.
        boot[label+"_saving_ci95"] = _interval(1 - a[key]/b[key])
        boot[label+"_half_ci95"] = _interval(a[key]-.5*b[key])
        boot[label+"_half_upper"] = boot[label+"_half_ci95"][1]
    out["pass_all"] = out["pass_loss"] and out["pass_seconds"] and out["pass_targets"]
    out["family_pass"] = (out["family_test_upper"] < MARGIN and out["family_seconds_upper"] <= 0.
                          and out["family_targets_upper"] <= 0.)
    boot["pass_all"] = (boot["test_upper"] < MARGIN and boot["seconds_half_upper"] <= 0.
                        and boot["targets_half_upper"] <= 0.)
    return out


def summarize(rows, controls=CONTROLS, primary=PRIMARY):
    """Return JSON-compatible summaries indexed by menu then policy name.

    Wins, exact ties and losses count works. same_choice counts contexts.
    zero_margin tests loss alone. zero_margin_both also requires resource
    limits against all primary references. All *_both fields use the full
    primary set, as does family_pass. Bootstrap intervals resample
    whole paired works as a sensitivity analysis and never replace t gates.
    Default controls require a common deployment horizon for every method.
    With custom controls only the six-full-fit references are checked for a
    shared horizon here. The driver verifies fixed candidates separately.
    """
    controls = (controls,) if isinstance(controls, str) else tuple(controls)
    primary = (primary,) if isinstance(primary, str) else tuple(primary)
    check(primary and set(primary) <= set(controls) and len(set(primary)) == len(primary)
          and len(set(controls)) == len(controls), "Invalid primary references or controls")
    samples = np.random.default_rng(SEED).integers(WORKS, size=(DRAWS, WORKS))
    output = {}
    for menu, names, groups in _panels(rows, controls):
        output[menu] = {}
        measured = {name: _measure(groups, name, samples) for name in names}
        for name in names:
            vs = {}
            for ref in controls:
                same = sum(c[name]["choice"] == c[ref]["choice"] for group in groups for c in group)
                vs[ref] = _compare(measured[name], measured[ref], same)
            passed = all(vs[r]["pass_all"] for r in primary)
            output[menu][name] = dict(measured[name][0], vs=vs, pass_both=passed,
                                      family_pass=all(vs[r]["family_pass"] for r in primary),
                                      zero_margin_both=passed and all(vs[r]["zero_margin"] for r in primary),
                                      bootstrap_pass_both=all(vs[r]["bootstrap"]["pass_all"] for r in primary))
    return output

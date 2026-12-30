"""Cost of two-book calibration for an independent batch of 24 decisions.

Each policy is evaluated as a standalone deployment. Both calibrated
policies pay the entire setup bill in each repetition. Warm costs exclude
setup. The archived probe3pat policy has no new calibration here and its
historical development costs are outside this comparison.

Average paired differences over the three repetitions of each work before
computing uncertainty. Bounds are marginal one-sided Student t approximations
conditional on the three realized calibrations. The primary intersection-
union test is paired versus wide6. Other comparisons are descriptive.
"""
from __future__ import annotations

from collections import defaultdict
import math
from statistics import fmean, median, stdev

from scripts.overnight_stats import MARGIN, USD_PER_SECOND
from tdmodel.horizon_metrics import check


NAMES = ("wide6", "paired", "single", "extremes", "race6", "probe3pat")
PRIMARY, SECONDARY, REFERENCE = "paired", "single", "wide6"
CALIBRATED = (PRIMARY, SECONDARY)
WORKS, REPS = 24, (0, 1, 2)
T95 = {24: 1.713871527747048, 23: 1.717144374380242}  # indexed by n, df = n-1
COSTS = ("seconds", "targets", "eval_targets")
MEASURES = (*COSTS, "all_targets", "test_loss")
SETUP_FIELDS = {"rep", *COSTS}
FIELDS = {*SETUP_FIELDS, "name", "dataset", "test_loss"}


def _validate(row, fields):
    check(isinstance(row, dict) and row.keys() == fields, "Invalid ledger fields")
    check(type(row["rep"]) is int and row["rep"] in REPS, "Invalid repetition")
    check(all(type(row[k]) is int and row[k] > 0 for k in ("targets", "eval_targets"))
          and all(type(row[k]) in (int, float) and 0 < row[k] < math.inf
                  for k in ("seconds", "test_loss") if k in fields), "Invalid measurement")


def _panel(rows, overhead):
    setup = {}
    for entry in overhead:
        _validate(entry, SETUP_FIELDS)
        check(entry["rep"] not in setup, "Duplicate calibration")
        setup[entry["rep"]] = entry
    check(len(setup) == len(REPS), "Incomplete calibration ledger")
    panel = defaultdict(dict)
    for row in rows:
        _validate(row, FIELDS)
        work, rep, name = row["dataset"], row["rep"], row["name"]
        check(isinstance(work, str) and work and work == work.strip() and name in NAMES,
              "Invalid work or policy")
        check((rep, name) not in panel[work], "Duplicate decision")
        panel[work][rep, name] = row
    check(len(panel) == WORKS and all(len(cells) == len(REPS)*len(NAMES) for cells in panel.values()),
          "Expected 24 works each evaluated by all six policies in each repetition")
    return {w: panel[w] for w in sorted(panel)}, setup


def _charge(row, setup):
    costs = {k: row[k] + (setup[k]/WORKS if setup else 0) for k in COSTS}
    return dict(**costs, all_targets=costs["targets"]+costs["eval_targets"], test_loss=row["test_loss"])


def _means(records):
    result = {key: fmean(r[key] for r in records) for key in MEASURES}
    result["usd"] = result["seconds"] * USD_PER_SECOND
    return result


def _bounds(values):
    n = len(values)
    mean = fmean(values)
    return mean, mean + T95[n]*stdev(values)/math.sqrt(n)


def _contrast(pairs):
    # pairs[work] contains either one repetition or all three. Retain
    # pairing before averaging, including in the half-cost contrasts.
    def differences(key, scale=1.):
        return [fmean(a[key]-scale*b[key] for a, b in trials) for trials in pairs.values()]

    delta = differences("test_loss")
    mean, upper = _bounds(delta)
    worst = max(delta)
    result = dict(test_delta=mean, test_upper=upper, pass_loss=upper < MARGIN,
                  zero_margin=upper <= 0., median_delta=median(delta),
                  wins=sum(x < 0 for x in delta), ties=delta.count(0.), losses=sum(x > 0 for x in delta),
                  worst_work=list(pairs)[delta.index(worst)], worst_delta=worst)
    for key in ("seconds", "targets", "all_targets"):
        # Ratio of pooled costs for the estimate. Use paired linear
        # differences for the bound to retain variation in both arms.
        candidate, reference = (math.fsum(pair[i][key] for trials in pairs.values() for pair in trials)
                                for i in range(2))
        gap, limit = _bounds(differences(key, .5))
        result[key+"_saving"] = 1-candidate/reference
        result[key+"_half_delta"] = gap
        result[key+"_half_upper"] = limit
        result["pass_"+key] = limit <= 0.
    result["pass_all"] = all(result["pass_"+k] for k in ("loss", "seconds", "targets"))
    return result


def _sensitivity(pairs):
    # Keep the 24-decision deployment definition fixed when assessing
    # influence. Dropping a work is not a change in the amortization period.
    omitted = {work: _contrast({w: trials for w, trials in pairs.items() if w != work})
               for work in pairs}
    keys = ("test_delta", "test_upper", "seconds_saving", "targets_saving", "all_targets_saving",
            "seconds_half_upper", "targets_half_upper", "all_targets_half_upper")
    ranges = {k: dict(low=min(v[k] for v in omitted.values()), high=max(v[k] for v in omitted.values()))
              for k in keys}
    return dict(**ranges, failed_omissions=[w for w, v in omitted.items() if not v["pass_all"]],
                passes=sum(v["pass_all"] for v in omitted.values()))


def summarize(rows, overhead):
    """Audit the complete ledger and report per-decision costs and test loss.

    Top-level method means include setup. Savings are fractions, positive
    test differences favor wide6, and dollar estimates allocate active
    device time at the two-device hourly rate. Training targets and elapsed
    seconds must each show at least 50% savings. The all-target and zero-loss
    checks are separate sensitivity analyses.
    """
    panel, setup = _panel(rows, overhead)
    methods = {}
    for name in NAMES:
        pairs = {work: [(_charge(cells[rep, name], setup[rep] if name in CALIBRATED else None),
                         _charge(cells[rep, REFERENCE], None)) for rep in REPS]
                 for work, cells in panel.items()}
        warm = [_charge(cells[rep, name], None) for cells in panel.values() for rep in REPS]
        charged = [a for trials in pairs.values() for a, _ in trials]
        by_rep = []
        for rep in REPS:
            subset = {w: [trials[rep]] for w, trials in pairs.items()}
            by_rep.append(dict(rep=rep, **_means([trials[rep][0] for trials in pairs.values()]),
                               warm=_means(warm[rep::len(REPS)]),
                               vs={REFERENCE: _contrast(subset)} if name != REFERENCE else {}))
        vs = {}
        if name != REFERENCE:
            vs[REFERENCE] = dict(**_contrast(pairs), leave_one_out=_sensitivity(pairs))
        methods[name] = dict(**_means(charged), warm=_means(warm), by_rep=by_rep, vs=vs)
    primary = methods[PRIMARY]["vs"][REFERENCE]
    return dict(works=WORKS, seeds_per_work=len(REPS), calibration_books_per_rep=2,
                overhead=[setup[rep].copy() for rep in REPS], charged_policies=list(CALIBRATED),
                primary=PRIMARY, secondary=SECONDARY, reference=REFERENCE, margin=MARGIN,
                one_sided_alpha=.05, t_critical=T95[WORKS], usd_per_device_s=USD_PER_SECOND,
                primary_pass=primary["pass_all"], zero_margin=primary["zero_margin"],
                secondary_pass=methods[SECONDARY]["vs"][REFERENCE]["pass_all"], methods=methods)

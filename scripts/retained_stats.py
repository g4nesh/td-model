"""Paired analysis of direct checkpoint deployment on the larger SwiGLU.

Seeds are repetitions within a work. Average them before estimating
uncertainty or counting wins. The single primary claim needs all three
one-sided bounds against both references (an intersection-union test).
The bounds are marginal Student t approximations, not a simultaneous
confidence region. Other contrasts are descriptive.
"""
from __future__ import annotations

from collections import defaultdict
import math
from statistics import fmean, median, stdev

from scripts.overnight_stats import MARGIN, USD_PER_SECOND
from scripts.overnight_text import CONFIRMATION, expected_manifest
from scripts.retained_policy import LIMITS, NAMES
from tdmodel.horizon_metrics import check


PRIMARY = "probe3pat"
REFERENCES = ("patience6", "wide6")
STARTS = dict(patience6=6, wide6=6, probe3pat=3, tuned1=1, default1=1, race6=6)
# Two misses require at least three measurements per surviving recipe.
MIN_BLOCKS = dict(patience6=18, wide6=18, probe3pat=7, tuned1=3, default1=3, race6=14)
SEEDS = 3
T95 = 1.713871527747048  # Student t quantile at 0.95 with 23 df.
MEASURES = ("seconds", "targets", "eval_targets", "test_loss")
FIELDS = {"dataset", "seed", "name", "choice", "pct", *MEASURES}


def _panel(rows):
    groups = defaultdict(dict)
    owners = {}
    outcomes = {}
    sizes = {work: expected_manifest(work)["files"]["test.txt"]["bytes"] for work in CONFIRMATION}
    for r in rows:
        check(isinstance(r, dict) and r.keys() == FIELDS, "Invalid retained ledger fields")
        work, seed, name = r["dataset"], r["seed"], r["name"]
        check(work in CONFIRMATION and name in NAMES and type(seed) is int and 0 <= seed < 2**32,
              "Unknown work, policy or seed")
        check(owners.setdefault(seed, work) == work, "Seed reused across works")
        check(type(r["choice"]) is int and r["choice"] in range(12)
              and type(r["pct"]) is int and r["pct"] in range(5, 101, 5), "Invalid checkpoint")
        check(all(type(r[k]) in (int, float) and 0 < r[k] < math.inf for k in ("test_loss", "seconds"))
              and all(type(r[k]) is int and r[k] > 0 for k in ("targets", "eval_targets")),
              "Missing or invalid measurement")
        # Each 5% block trains for 80 updates. Also charge an initial
        # evaluation per recipe, one retained checkpoint check and the test.
        blocks, remainder = divmod(r["targets"], 80*32*64)
        check(remainder == 0 and MIN_BLOCKS[name] <= blocks and r["pct"] <= 5*blocks <= LIMITS[name],
              "Impossible training budget")
        test = (sizes[work]-1)//64*64
        check(r["eval_targets"] == (blocks+STARTS[name]+1)*2*128*64 + test,
              "Evaluation budget mismatch")
        key = seed, r["choice"], r["pct"]
        check(outcomes.setdefault(key, r["test_loss"]) == r["test_loss"],
              "Conflicting test losses for paired checkpoint")
        cell = groups[work].setdefault(seed, {})
        check(name not in cell, "Duplicate retained decision")
        cell[name] = r
    check(len(groups) == len(CONFIRMATION) == 24 and
          all(len(seeds) == SEEDS and all(len(cell) == len(NAMES) for cell in seeds.values())
              for seeds in groups.values()), "Incomplete retained comparison")
    return {work: [groups[work][seed] for seed in sorted(groups[work])] for work in CONFIRMATION}


def _compare(groups, name, ref):
    def paired(key, scale=1.):
        changes = [fmean(c[name][key] - scale*c[ref][key] for c in cells) for cells in groups.values()]
        mean = fmean(changes)
        return changes, mean, mean + T95*stdev(changes)/math.sqrt(len(changes))

    def total(policy, key):
        return math.fsum(c[policy][key] for cells in groups.values() for c in cells)

    delta, mean, upper = paired("test_loss")
    worst = max(delta)
    result = dict(test_delta=mean, test_upper=upper, pass_loss=upper < MARGIN,
                  zero_margin=upper <= 0., wins=sum(v < 0 for v in delta), ties=delta.count(0.),
                  losses=sum(v > 0 for v in delta), worst_work=CONFIRMATION[delta.index(worst)],
                  worst_delta=worst)
    for key in ("seconds", "targets"):
        # Savings are ratios of pooled costs. Test the equivalent linear
        # contrast so that the paired bound includes baseline variability.
        _, gap, limit = paired(key, .5)
        result[key+"_saving"] = 1-total(name, key)/total(ref, key)
        result[key+"_half_delta"] = gap
        result[key+"_half_upper"] = limit
        result["pass_"+key] = limit <= 0.
    result["pass_all"] = all(result["pass_"+k] for k in ("loss", "seconds", "targets"))
    return result


def summarize(rows):
    """Return JSON-ready summaries for a complete audited 24 x 3 x 6 ledger.

    Positive test differences favor the reference. Per-decision means
    charge the recorded end-to-end time once. The median is over the
    72 selected checkpoint percentages. Dollar estimates allocate the
    two-device rate proportionally to measured device time.
    """
    groups = _panel(rows)
    methods = {}
    for name in NAMES:
        trials = [cell[name] for cells in groups.values() for cell in cells]
        means = {k: fmean(r[k] for r in trials) for k in MEASURES}
        contrasts = {ref: _compare(groups, name, ref) for ref in (*REFERENCES, PRIMARY) if ref != name}
        methods[name] = dict(**means, usd=means["seconds"]*USD_PER_SECOND,
                             median_pct=median(r["pct"] for r in trials), vs=contrasts)
    primary = methods[PRIMARY]["vs"]
    return dict(works=len(groups), seeds_per_work=SEEDS, primary=PRIMARY, references=list(REFERENCES),
                margin=MARGIN, one_sided_alpha=.05, t_critical=T95, usd_per_device_s=USD_PER_SECOND,
                primary_pass=all(primary[ref]["pass_all"] for ref in REFERENCES),
                zero_loss_both=all(primary[ref]["zero_margin"] for ref in REFERENCES),
                methods=methods)

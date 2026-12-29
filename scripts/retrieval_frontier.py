"""Exploratory validation-only analysis of the funded retrieval experiment.

    python -m scripts.retrieval_frontier BASE OUTPUT

BASE/{pair0,pair1,pair2,scale} needs summary.json, decisions.json,
search/complete{0,1}.json and search/final/<run_id>.json. The digest chain
starts at each previously audited summary. No weights, test files, prompts,
or replay of the original predictor are required.
"""
from __future__ import annotations

import argparse
from itertools import combinations, product
from math import comb, fsum, isclose
from pathlib import Path
from statistics import fmean

from scripts.agent_bank import RATES
from scripts.agent_search import NO_AGENT
from scripts.exposure_select import REUSE_THRESHOLD
from scripts.retrieval_policies import POLICIES, SLATES, TAPE
from scripts.retrieval_text import CORPORA, TRAIN_BYTES
from tdmodel.horizon_metrics import check, number, read
from tdmodel.trajectory_collect import file_sha, write_json


FULL = 6400 * 512
CEILINGS = (3, 6, 9, 12)
STUDIES = ("pair0", "pair1", "pair2", "scale")
METHODS = tuple(p for p in POLICIES if p != "grid")
RATE_ONLY = {"two_smallest": (0, 1), "two_largest": (2, 3),
             "extremes": (0, 3), "middle": (1, 2)}
NOTES = (
    "Exploratory search validation only. Regret is final validation loss of the best completed rate "
    "minus the best of all 24 on that search seed, in nats per byte. Lower is better.",
    "Each point truncates the original funded trace to whole rounds. Qwen still saw its original "
    "12-run, 600-second budget. This cannot estimate how it would respond to a smaller budget prompt.",
    "One full fit is 3,276,800 training targets. Fraction used divides by the current target ceiling. "
    "Charged search seconds include ranking and measured training costs. Actual spend can differ. "
    "The sequential grid fits even the smallest ceiling. The four-at-once grid is omitted.",
    "Uniform k samples k distinct completed rates from 24 without replacement. Its exact expectation "
    "matches only the target ceiling. Seconds use mean recorded fit time times k, excluding selection "
    "overhead. The 600-second cutoff is not applied to this reference.",
    "Means give each work equal weight across its two seeds and included nested prefixes. The 60k minus "
    "180k difference mixes data reuse with content. The width-512 panel repeats two of the six works.",
    "Fixed slates use the same four rates at 20% and complete two. Only rounds funded by all five "
    "rankers in the same context enter the matched comparison. No adaptive proposals or prior results.",
    "No fresh-seed test losses, deployment costs or claims of generalization enter these diagnostics.",
    "Post hoc controls choose two rates without a training prefix. The analysis runs "
    "no new training, deployment, test or Qwen calls. The comparison holds the offers fixed, "
    "with two full fits implied per group versus 2.4 for a prefix ranker. No time is imputed to the controls.",
    "The reuse_32 rule was chosen after inspecting pair0 and pair1, covering four of the six works. "
    "At 32 or more planned training targets per training byte it takes the two smallest rates, "
    "otherwise the middle two. Its pooled results are exploratory and include the discovery data.",
)


def uniform_regret(losses, k):
    """P(minimum has 0-based rank j) = C(n-j-1,k-1) / C(n,k), including ties."""
    ordered = sorted(losses)
    n = len(ordered)
    check(type(k) is int and 1 <= k <= n and all(number(x) for x in ordered), "Invalid random sample")
    return fsum((ordered[j]-ordered[0])*comb(n-j-1, k-1) for j in range(n-k+1))/comb(n, k)


def _rate_pairs(offers, train_bytes):
    """Use only the offered rates and, for reuse_32, the planned data size."""
    ordered = sorted(offers, key=RATES.__getitem__)
    check(len(ordered) == len(set(ordered)) == 4, "Expected four distinct offers")
    pairs = {name: [(ordered[i], ordered[j])] for name, (i, j) in RATE_ONLY.items()}
    pairs["reuse_32"] = pairs["two_smallest" if FULL >= REUSE_THRESHOLD*train_bytes else "middle"]
    pairs["uniform_pair"] = list(combinations(ordered, 2))
    return pairs


def _control_group(offers, selected, losses, train_bytes):
    """Record full validation outcomes for all possible draws on a single slate."""
    check(set(selected) == set(SLATES) and all(len(pair) == len(set(pair)) == 2 and
          set(pair) <= set(offers) for pair in selected.values()), "Invalid matched promotions")
    choices = {p: [pair] for p, pair in selected.items()} | _rate_pairs(offers, train_bytes)
    best = min(losses[i] for i in offers)
    return dict(offers=tuple(offers), best=best, oracle=min(losses),
                outcomes={p: [min(losses[i], losses[j]) for i, j in pairs] for p, pairs in choices.items()})


def _controls(groups):
    """Average within context first. Random-pair draws are independent by group."""
    check(1 <= len(groups) <= 5, "Unexpected matched group count")
    out = {}
    for p in groups[0]["outcomes"]:
        choices = [g["outcomes"][p] for g in groups]
        # At most six choices per group and five groups. Enumerate all 7,776
        # paths for the random control to avoid taking a minimum of means.
        out[p] = dict(
            promotion_regret=fmean(fmean(v-g["best"] for v in g["outcomes"][p]) for g in groups),
            retained=fmean(fmean(v == g["best"] for v in g["outcomes"][p]) for g in groups),
            incumbent_regret=fmean(min(path)-groups[0]["oracle"] for path in product(*choices)))
    return out


def _control_panels(data):
    scores = {key: _controls(groups) for key, groups in data.items()}
    panels = {}
    for level in (*TRAIN_BYTES, None):
        keys = [key for key in scores if level is None or key[1] == level]
        means = _means([scores[k] for k in keys])
        for row in means.values():
            row["vs_blend50"] = row["promotion_regret"]-means["slate_blend50"]["promotion_regret"]
        panels[str(level) if level else "pooled"] = dict(
            contexts=len(keys), groups=sum(len(data[k]) for k in keys), methods=means)
    return panels


def _negative_controls(main, scale):
    """Pair identical book, seed, training size and offered quartet across widths."""
    large, small = {}, {}
    for key, value in scale.items():
        a, b = main[key]["groups"], value["groups"]
        n = min(len(a), len(b))
        check([g["offers"] for g in a[:n]] == [g["offers"] for g in b[:n]], "Cross-width offers differ")
        small[key], large[key] = a[:n], b[:n]
    return dict(all_320=_control_panels({key: x["groups"] for key, x in main.items()}),
                matched_320=_control_panels(small), matched_512=_control_panels(large))


def _curve(row, losses):
    """Recompute the incumbent from paid completions, independent of recorded regret."""
    p, trace = row["policy"], row["trajectory"]
    grid = p in ("grid", "grid_full")
    width = 1 if p == "grid_full" else 4
    cost = width*FULL if grid else 12*FULL//5
    revealed, finished, curve = [], set(), []
    previous = 0.
    for turn, step in enumerate(trace, 1):
        offers, chosen = step["offers"], step["finished"]
        revealed.extend(offers)
        check(len(offers) == width and len(set(revealed)) == len(revealed) and
              all(type(i) is int and 0 <= i < len(losses) for i in revealed) and
              len(chosen) == len(set(chosen)) == (width if grid else 2) and
              set(chosen) <= set(offers), "Unexpected offers or completions")
        finished.update(chosen)
        incumbent = min(finished, key=lambda i: (losses[i], i))
        regret = losses[incumbent]-min(losses)
        promotion = min(losses[i] for i in chosen)-min(losses[i] for i in offers)
        check(step["incumbent"] == incumbent and step["regret"] == regret and
              step["promotion_regret"] == promotion, "Validation incumbent or promotion drift")
        check(step["targets"] == cost*turn <= 12*FULL and number(step["seconds"]) and
              previous < step["seconds"] <= 600, "Invalid funded round")
        previous = step["seconds"]
        curve.append(dict(regret=regret, promotion=promotion, targets=cost*turn, seconds=previous))
    check(curve and len(curve) == row["rounds"] and curve[-1]["targets"] == row["targets"] and
          isclose(previous, row["search_s"]) and row["index"] == incumbent and
          row["validation"] == losses[incumbent], "Invalid final search choice")
    if p in SLATES or grid:
        check(tuple(revealed) == (TAPE if p in SLATES else NO_AGENT)[:len(revealed)], "Slate or grid drift")
    return curve


def _observations(panel, losses, times):
    check(set(panel) == set(POLICIES), "Incomplete policy panel")
    first = panel["qwen"]["trajectory"][0]["offers"]
    check(all(v["trajectory"][0]["offers"] == first for p, v in panel.items()
              if p not in (*SLATES, "grid", "grid_full")), "Different initial proposals")
    curves = {p: _curve(row, losses) for p, row in panel.items()}
    frontiers = {}
    for k in CEILINGS:
        points = {}
        for p in METHODS:
            last = [r for r in curves[p] if r["targets"] <= k*FULL][-1]
            points[p] = dict(regret=last["regret"], seconds=last["seconds"],
                             target_fraction=last["targets"]/(k*FULL))
        points["uniform_k"] = dict(regret=uniform_regret(losses, k), seconds=k*fmean(times),
                                   target_fraction=1., max_fit_seconds=fsum(sorted(times)[-k:]))
        frontiers[str(k)] = points
    n = min(len(curves[p]) for p in SLATES)
    matched = {}
    for p in SLATES:
        kept = curves[p][:n]
        matched[p] = dict(rounds=n, promotion_regret=fmean(r["promotion"] for r in kept),
                          retained=fmean(r["promotion"] == 0 for r in kept),
                          incumbent_regret=kept[-1]["regret"], seconds=kept[-1]["seconds"],
                          target_fraction=kept[-1]["targets"]/(12*FULL))
    groups = [_control_group(TAPE[4*j:4*j+4], {p: panel[p]["trajectory"][j]["finished"] for p in SLATES},
                             losses, panel["qwen"]["train_bytes"]) for j in range(n)]
    return dict(ceilings=frontiers, matched=matched, groups=groups)


def _read_root(root, name):
    summary = read(root/"summary.json")
    design = summary["design"]
    start = 0 if name == "scale" else 2*STUDIES.index(name)
    books = CORPORA[start:start+2]
    width = 512 if name == "scale" else 320
    check(design["study"] == name and design["width"] == width and design["steps"] == 6400 and
          design["books"] == sorted(books) and design["train_bytes"] == list(TRAIN_BYTES) and
          design["rates"] == list(RATES) and design["policies"] == list(POLICIES) and
          design["cap"] == 600 and design["max_search_targets"] == 12*FULL and
          file_sha(root/"decisions.json") == summary["decisions_sha256"], "Unexpected design or decision hash")
    contexts = {f"{b}-{size//1000}k-s{s}": (b, size, s) for b, size, s in product(books, TRAIN_BYTES, (0, 1))}
    panels = {d: {} for d in contexts}
    for row in read(root/"decisions.json"):
        d, p = row["dataset"], row["policy"]
        check(d in contexts and p not in panels[d] and
              contexts[d] == (row["book"], row["train_bytes"], row["seed_index"]), "Unexpected decision")
        panels[d][p] = row
    out = {}
    for gpu in (0, 1):
        path = f"search/complete{gpu}.json"
        check(file_sha(root/path) == summary["inputs"][path], "Search receipt hash mismatch")
        receipt = read(root/path)
        shard = [d for d, (_, _, s) in contexts.items() if s == gpu]
        check(receipt["status"] == "completed" and receipt["phase"] == "search" and
              receipt["gpu"] == gpu and not receipt["interrupted"] and
              receipt["binding"] == summary["inputs"]["freeze.json"] and
              set(receipt["records"]) == {f"{d}-{i:02d}" for d in shard for i in range(24)},
              "Incomplete search receipt")
        for d in shard:
            book, size, s = contexts[d]
            seed = 900000+2*CORPORA.index(book)+s
            check(all(r["search_seed"] == seed for r in panels[d].values()), "Wrong decision seed")
            losses, times = [], []
            for i, rate in enumerate(RATES):
                rid = f"{d}-{i:02d}"
                path = root/"search"/"final"/(rid+".json")
                entry = receipt["records"][rid]
                check(file_sha(path) == entry["final"], "Changed search record")
                rec = read(path)
                row = rec["row"]
                check(rec["binding"] == receipt["binding"] and rec["stage"] == "full" and
                      rec["status"] == "completed" and rec["gpu"] == str(gpu) and
                      rec["targets"] == entry["targets"] == FULL and row["dataset"] == d and
                      row["run_id"] == rid and row["lr"] == rate and row["seed"] == seed and
                      row["width"] == width and row["train_bytes"] == size and row["steps"] == 6400 and
                      len(rec["validation"]) == 7 and rec["grid"] == [0, 320, 640, 960, 1280, 1920, 6400]
                      and number(rec["validation"][-1]) and rec["validation"][-1] >= 0 and
                      number(rec["elapsed_s"]) and rec["elapsed_s"] == entry["elapsed_s"] > 0,
                      "Invalid learning-rate trajectory")
                losses.append(rec["validation"][-1])
                times.append(rec["elapsed_s"])
            out[contexts[d]] = _observations(panels[d], losses, times)
    return out


def _means(entries):
    return {p: {metric: fmean(item[p][metric] for item in entries) for metric in values}
            for p, values in entries[0].items()}


def _panel(entries):
    ceilings = {}
    for k in map(str, CEILINGS):
        points = _means([x["ceilings"][k] for x in entries])
        points["uniform_k"]["contexts_possible_over_600"] = sum(
            x["ceilings"][k]["uniform_k"]["max_fit_seconds"] > 600 for x in entries)
        for r in points.values():
            r["vs_grid_full"] = r["regret"]-points["grid_full"]["regret"]
            r["vs_qwen"] = r["regret"]-points["qwen"]["regret"]
        ceilings[k] = points
    matched = _means([x["matched"] for x in entries])
    for r in matched.values():
        r["vs_slate_qwen"] = r["promotion_regret"]-matched["slate_qwen"]["promotion_regret"]
    return dict(contexts=len(entries), ceilings=ceilings, matched=matched)


def _summarize(data):
    panels = {str(level): _panel([v for (_, size, _), v in data.items() if size == level])
              for level in TRAIN_BYTES}
    panels["pooled"] = _panel(list(data.values()))
    high, low = (panels[str(level)]["ceilings"] for level in TRAIN_BYTES)
    gap = {k: {p: high[k][p]["regret"]-low[k][p]["regret"] for p in high[k]} for k in high}
    return dict(panels=panels, regret_60k_minus_180k=gap)


def analyze(base):
    """Check the small export and keep the two widths separate."""
    base = Path(base)
    main, provenance = {}, {}
    for study in STUDIES:
        root = base/study
        points = _read_root(root, study)
        provenance[study] = file_sha(root/"summary.json")
        if study == "scale":
            scale = points
        else:
            main.update(points)
    check(len(main) == 24 and len(scale) == 8 and scale.keys() <= main.keys(), "Study coverage mismatch")
    return dict(notes=list(NOTES), summary_sha256=provenance, script_sha256=file_sha(__file__),
                negative_controls=_negative_controls(main, scale),
                widths={"320": _summarize(main), "512": _summarize(scale)})


def markdown(result):
    lines = ["# Search validation at smaller target ceilings", "", *[f"- {n}" for n in NOTES]]
    for width, data in result["widths"].items():
        panel = data["panels"]["pooled"]
        lines.extend(["", f"## Width {width} across {panel['contexts']} contexts", "",
                      "Each cell shows mean regret / charged search seconds / percent of ceiling used. "
                      "The last column shows the 60k minus 180k regret gap at 12 fits.",
                      "", "| Method | 3 fits | 6 fits | 9 fits | 12 fits | Gap |",
                      "|---|---:|---:|---:|---:|---:|"])
        for p in ("grid_full", "uniform_k", "qwen", "rp_local", "reversal_split", "blend50",
                  "slate_qwen", "slate_blend50"):
            cells = [panel["ceilings"][str(k)][p] for k in CEILINGS]
            scores = " | ".join(f"{r['regret']:.5f} / {r['seconds']:.1f} / {r['target_fraction']:.0%}" for r in cells)
            lines.append(f"| {p} | {scores} | {data['regret_60k_minus_180k']['12'][p]:+.5f} |")
        lines.extend(["", "### Matched promotions at 20% of training", "",
                      "Retention counts how often one of the two promoted rates achieves the best "
                      "final validation loss among the four offers. Promotion regret is the loss gap "
                      "to that best offer. Each context contributes its own mean over matched rounds.",
                      "", "| Ranker | Rounds per context | Retained | Promotion regret | 60k | 180k | Seconds |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        for p, r in panel["matched"].items():
            a, b = (data["panels"][str(l)]["matched"][p]["promotion_regret"] for l in TRAIN_BYTES)
            lines.append(f"| {p} | {r['rounds']:.2f} | {r['retained']:.1%} | {r['promotion_regret']:.5f} "
                         f"| {a:.5f} | {b:.5f} | {r['seconds']:.1f} |")
    lines.extend(["", "## Can rate alone explain the result?", "",
                  "Four controls use only the offered rates. The exploratory reuse_32 control also uses "
                  "training size and was chosen after inspecting pair0 and pair1. "
                  "The random pair averages all six choices per group and all joint paths across groups. "
                  "Each cell shows promotion regret / retention / incumbent regret against all 24. "
                  "Only the last two tables match both widths on the same two works, sizes, seeds and offers. "
                  "These are validation comparisons at a fixed number of offers. No extra fit or test was run."])
    for name, title in (("all_320", "Width 320, all six works"), ("matched_320", "Width 320, matched works"),
                        ("matched_512", "Width 512, matched works")):
        panels = result["negative_controls"][name]
        lines.extend(["", f"### {title} ({panels['pooled']['groups']} groups)", "",
                      "| Rule | 60k | 180k | Pooled |", "|---|---:|---:|---:|"])
        for p in (*SLATES, *RATE_ONLY, "reuse_32", "uniform_pair"):
            values = [panels[k]["methods"][p] for k in ("60000", "180000", "pooled")]
            cells = " | ".join(f"{r['promotion_regret']:.5f} / {r['retained']:.1%} / "
                               f"{r['incumbent_regret']:.5f}" for r in values)
            lines.append(f"| {p} | {cells} |")
    return "\n".join(lines)+"\n"


def report(base, output):
    result = analyze(base)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    table = markdown(result)
    check(all(not (output/f).exists() for f in ("frontier.json", "frontier.md")), "Output exists")
    write_json(output/"frontier.json", result)
    with (output/"frontier.md").open("x", encoding="utf-8") as stream:
        stream.write(table)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report(args.base, args.output)

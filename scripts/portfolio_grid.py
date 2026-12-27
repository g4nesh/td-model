"""Stress-test positional transfer on fresh seeds under a controlled range shift."""
from itertools import product
from pathlib import Path
import random
import sys

import numpy as np

from scripts import portfolio_run as pr, portfolio_transfer as tr
from tdmodel import rate_portfolio as rp, portfolio_trajectory as pt
from tdmodel.horizon_collect import now
from tdmodel.horizon_metrics import check, read
from tdmodel.trajectory_collect import file_sha, write_json

SOURCES = (*tr.SOURCES, "scripts/portfolio_grid.py", "scripts/portfolio_grid.md",
           "scripts/portfolio_followup.md")
profiles, fit = tr.profiles, tr.fit
SCALES = (.60, 1.30)


def corpus(series):
    check(series == "E", "Expected E")
    return pr.text


def design(series):
    corpus(series)
    panels, rows = {}, {}
    for j, (arch, text, passes, scale) in enumerate(product(
            ("causal_mixer", "ema_ssm"), ("monte", "david"), (5, 20), SCALES)):
        for rep in range(2):
            name = f"E{j:02d}{rep}"
            ids = panels[name] = [name+c for c in "abcd"]
            rates = [round(scale*r, 7) for r in pr.RATES]
            seed = 760000 + 2*(j//2) + rep
            random.Random(seed+j%2*777).shuffle(rates)
            for i, lr in zip(ids, rates):
                rows[i] = dict(run_id=i, dataset=text, architecture=arch, cell=arch, steps=2560,
                               width=128, parameters=pr.ge.parameters(arch, 128),
                               train_bytes=512*2560//passes, seed=seed, lr=lr, wd=.075, schedule="cosine")
                pr.ge.config(rows[i])
    return panels, rows


def prepare(folder):
    panels, rows = design(folder.name)
    model = fit()
    # All ordinal columns must correspond to the same grid in the source bank.
    history = rp._history()
    check(all(np.allclose(np.exp(f["blocks"]["base"][0])*.0026, pr.RATES)
              for _, f, _ in history if not f["mixed"]), "Inconsistent reference rates")
    write_json(folder/"fit.json", model)
    write_json(folder/"plan.json", dict(panels=panels, rows=rows, profiles=profiles(folder.parent),
               frozen=pr.SHA, fit=file_sha(folder/"fit.json"), sources={f: file_sha(f) for f in SOURCES},
               corpora={s: pr.text.audit_dataset(s) for s in ("monte", "david")}, created=now()))


def interpolate(loss, rates):
    """Transfer each scenario independently, keeping finite boundary slopes."""
    old, new = np.log(pr.RATES), np.log(rates)
    left = np.clip(np.searchsorted(old, new)-1, 0, len(old)-2)
    t = (new-old[left])/(old[left+1]-old[left])
    return (1-t)*loss[:, left] + t*loss[:, left+1]


def rank(model, panel, arch):
    orders, estimates = tr.rank(model, panel, arch)
    ids, features = rp._panel(panel)
    bank = model["new"]["bank"]
    loss = np.asarray([item["loss"] for item in bank])
    shifted = interpolate(loss, [panel[i]["lr"] for i in ids])
    fixed = rp._distances(bank, features, "static")
    weight = rp._kernel(fixed + rp._distances(bank, features, "dynamic"))
    for name, scores in {
            "grid_local": weight @ shifted, "grid_recipe": rp._kernel(fixed) @ shifted,
            "grid_half": weight @ ((loss+shifted)*.5)}.items():
        orders[name] = [ids[j] for j in rp._order(scores)]
    orders["grid_hedge"] = [ids[j] for j in rp._pair(shifted, weight)]
    voters = ("grid_local", "grid_local", "guarded", "reversal_split", "rp_relative")
    orders["grid_guard"] = sorted(ids, key=lambda i: sum(orders[m].index(i) for m in voters))
    return orders, estimates


def run(folder):
    corpus(folder.name)
    saved = pr.prepare, pr.rank
    try:
        pr.prepare, pr.rank = prepare, rank
        pr.run(folder)
    finally:
        pr.prepare, pr.rank = saved


def score_paths(folder):
    # Retain the original A–D report and its exact scorer checksum.
    from scripts import portfolio_paths as paths
    model = pt.fit()
    files = {k: folder/(k+".json") for k in ("plan", "gate", "issued", "trajectories", "fit", "audit")}
    plan, gate, issue, truth, fitted, audit = map(read, files.values())
    check(audit["status"] == "passed" and audit["gate"] == file_sha(files["gate"])
          and gate["plan"] == file_sha(files["plan"]) and gate["issued"] == file_sha(files["issued"])
          and plan["fit"] == file_sha(files["fit"]) and model["training"] == fitted["trajectory"]["training"],
          "Changed E artifacts")
    bundle = paths._forecast("E", model, plan, issue)
    summary = paths.summarize(paths._records("E", plan, issue, bundle, truth), model)
    summary.update(series="E", regime="prospective", files={k: file_sha(v) for k, v in files.items()},
                   wrapper_sha256=file_sha(__file__))
    paths.save(folder/"paths.json", summary)


if __name__ == "__main__":
    if sys.argv[1] == "--score-paths":
        score_paths(Path(sys.argv[2])/"E")
    else:
        run(Path(sys.argv[1])/"E")

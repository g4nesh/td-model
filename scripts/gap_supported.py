"""Support amendment to the secondary challenge before Qwen or any continuations.

The legacy curve simulator cannot score half the rates. Exclude that control
for the entire experiment. Keep the original plan, all runs and all other rules.
"""
from collections import defaultdict
from pathlib import Path
import sys
import time

from scripts import gap_stress_gate as registered
from scripts.gap_gate import decode, rank_all, gf, local_variants, SOURCES
from scripts.gap_stress_collect import validate
from scripts.gap_version import issued_sources
from tdmodel.horizon_collect import now
from tdmodel.horizon_metrics import read, check
from tdmodel.trajectory_collect import file_sha, write_json

PLAN = "0d63fc727307c3c61b1738d3b14368f97499bcc4b74bca810e38cd6b324e9562"


def forecast(inputs, fitted):
    forecasts = defaultdict(dict)
    start = time.monotonic()
    for i, x in inputs.items():
        for method, result in gf.predict(fitted, x).items():
            forecasts[method][i] = result
    numerical = time.monotonic()-start
    start = time.monotonic()
    for i, x in inputs.items():
        masked = gf.predict(fitted, dict(x, train=x["validation"]))
        forecasts["gap_masked"][i] = masked["gap_ensemble"]
        for method, result in local_variants(x).items():
            forecasts[method][i] = result
    return dict(forecasts=dict(forecasts), previous_curves={},
                cpu=dict(historical_predictions_s=numerical, controls_s=time.monotonic()-start))


def issue(root, digest=PLAN):
    check(digest == PLAN, "Original plan required")
    plan, work = validate(root, "prefix", digest)
    w = read(root/"prefix-wave.json")
    check(w["digest"] == digest and w["work"] == work and w["codes"] == [0]*8, "Incomplete prefixes")
    fixed = read(root/"fitted.json")
    check(file_sha(root/"fitted.json") == file_sha(registered.PREVIOUS/"fitted.json") and fixed["model"] == gf.fit()
          and fixed["sources"] == issued_sources(SOURCES) and fixed["weights"] == file_sha(root/"weights.json"),
          "Reused model drift")
    inputs, context, receipts = {}, {}, {}
    for p, ids in plan["panels"].items():
        row = plan["rows"][ids[0]]
        context[p] = {k:row[k] for k in ("steps","train_bytes","parameters")}
        context[p]["dataset"] = {"war":"War and Peace", "lesmis":"Les Misérables"}[row["dataset"]]
        context[p]["architecture"] = {"ema_ssm":"gated exponential-trace state space",
                                      "causal_mixer":"causal temporal MLP mixer"}[row["architecture"]]
        for rid in ids:
            path = root/"prefix"/(rid+".json")
            r = read(path)
            check(r["row"] == plan["rows"][rid] and r["stage"] == "prefix" and r["plan"] == digest
                  and r["gate"] is None and r["updates"]*5 == row["steps"] and r["targets"] == 512*r["updates"],
                  "Invalid input")
            inputs[rid] = dict(train=r["train"], validation=r["validation"],
                               **{k:r["row"][k] for k in gf.INPUT_KEYS-{"train","validation"}})
            receipts[str(path.relative_to(root))] = file_sha(path)
    result = forecast(inputs, fixed["model"])
    unsupported = sorted(i for i,x in inputs.items() if x["lr"] > .00265)
    check(len(unsupported) == 32 and len(result["forecasts"]) == 22, "Legacy control coverage")
    return dict(issued=now(), plan=digest, weights=fixed["weights"], fit=file_sha(root/"fitted.json"),
                sources={s:file_sha(s) for s in (*SOURCES, "scripts/gap_stress_gate.py", "scripts/gap_version.py",
                                                 "scripts/gap_supported.py")},
                exclusions=dict(method="previous_blend", reason="Outside supported peak LR range",
                                maximum_peak=.00265, unsupported=unsupported, omitted_policies=5),
                panels=plan["panels"], context=context, inputs=inputs, prefix=receipts, **result)


def seal(root, digest=PLAN):
    issued = read(root/"issued.json")
    check(all(issued[k] == v for k,v in issue(root,digest).items() if k not in ("issued","cpu")), "Forecast drift")
    scores, usage, bindings = decode(root, issued)
    rankings = rank_all(issued, scores)
    check(len(rankings) == 115 and len(usage) == 16, "Incomplete rankings")
    return dict(created=now(), plan=digest, issued=file_sha(root/"issued.json"), scores=scores, usage=usage,
                bindings=bindings, rankings=rankings, dense=file_sha("scripts/gap_stress_dense.py"))


if __name__ == "__main__":
    root, mode, digest = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    check(not (root/"final").exists() and mode in ("issue", "seal"), "Invalid decision stage")
    result = (issue if mode == "issue" else seal)(root, digest)
    write_json(root/("issued.json" if mode == "issue" else "gate.json"), result)

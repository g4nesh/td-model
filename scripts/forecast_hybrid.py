"""One-shot validation loss and byte-perplexity forecasts, with no training or outcome files."""
import argparse
import json
import math
from pathlib import Path

from tdmodel import hybrid_study, double_collect
from tdmodel.horizon_metrics import read, check
from tdmodel.trajectory_collect import file_sha

BUNDLE = Path(__file__).resolve().parents[1]/"reports"/"hybrid-transfer-2026-12-27"


def forecast(prefix, method="hybrid_primary", bundle=BUNDLE):
    """Accept one complete visible prefix and the planned number of steps only."""
    check(isinstance(prefix,dict) and set(prefix)==hybrid_study.VISIBLE|{"steps"}, "Expected exactly one visible prefix and steps")
    steps=prefix["steps"]
    check(type(steps) is int and steps in (1600,3200),"Expected a 1600 or 3200 step recipe")
    runner=hybrid_study if steps==1600 else double_collect
    check(method in runner.methods(),"Unknown method for that horizon")
    # Exact weights and training code used to generate the prospectively sealed vectors.
    check(file_sha(bundle/"lock.json")==double_collect.PARENT,"Unexpected model lock")
    lock=read(bundle/"lock.json")
    for field in ("model","legacy","plan"):
        check(file_sha(bundle/(field+".json"))==lock[field],f"Changed {field}")
    root=Path(__file__).resolve().parents[1]
    plan=read(bundle/("plan.json" if steps==1600 else "double-plan.json"))
    if steps==3200:
        check(file_sha(bundle/"double-plan.json")=="9c7f83ce4b64b0c381b5c24ddfec147cc620930bef17e3c3259a034705766f64","Changed 3200-step plan")
        check(plan["parent_lock"]==double_collect.PARENT,"Changed parent")
    for path,digest in plan["sources"].items():
        check(file_sha(root/path)==digest,f"Source changed: {path}")
    visible={k:v for k,v in prefix.items() if k!="steps"}
    hybrid_study.hybrid_fit.validate(visible)
    outputs=runner.predict(read(bundle/"model.json"),read(bundle/"legacy.json"),visible)
    stride=steps//20
    return dict(method=method, architecture=prefix["architecture"], steps=steps,
                lr=prefix["lr"],schedule=prefix["schedule"],observations=list(range(0,stride*5,stride)),
                model_lock=double_collect.PARENT,
                forecast=[dict(step=t,nll=value,byte_perplexity=math.exp(value))
                          for t,value in zip(range(stride*5,steps+1,stride),outputs[method],strict=True)])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix",type=Path)
    parser.add_argument("--method",default="hybrid_primary")
    args=parser.parse_args()
    print(json.dumps(forecast(read(args.prefix),args.method),allow_nan=False,indent=2))

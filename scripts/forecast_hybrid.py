"""One-shot validation loss and byte-perplexity forecasts, with no training or outcome files."""
import argparse
import json
import math
from pathlib import Path

from tdmodel import hybrid_study, double_collect
from scripts.hybrid_progress import project
from tdmodel.horizon_metrics import read, check
from tdmodel.trajectory_collect import file_sha

ADAPTIVE_SOURCES = {
    "hybrid_adaptive.py": "d0d1bd5423a5497952a20644a4808b482f2eccba170137125ea6d821d49ec35b",
    "hybrid_shift_sensitivity.py": "2583ed1b7a24dfc21b0ff579d08286e1efd15b41d550b26e2ca763bee5b69dbc"
}
BUNDLE = Path(__file__).resolve().parents[1]/"reports"/"hybrid-transfer-2026-12-27"


def forecast(prefix, method="hybrid_primary", bundle=BUNDLE):
    """Accept one complete visible prefix and the planned number of steps only."""
    fields=hybrid_study.VISIBLE|{"steps"}
    progress=method in double_collect.PROGRESS or method=="adaptive"
    check(isinstance(prefix,dict) and (set(prefix)==fields or (progress and set(prefix)==fields-{"state"})),
          "Expected exactly one visible prefix and steps")
    steps=prefix["steps"]
    check(type(steps) is int and steps in (1600,3200),"Expected a 1600 or 3200 step recipe")
    runner=hybrid_study if steps==1600 else double_collect
    check(progress or method in runner.methods(),"Unknown method for that horizon")
    # Exact weights and training code used to generate the prospectively sealed vectors.
    check(file_sha(bundle/"lock.json")==double_collect.PARENT,"Unexpected model lock")
    lock=read(bundle/"lock.json")
    for field in ("model","legacy","plan"):
        check(file_sha(bundle/(field+".json"))==lock[field],f"Changed {field}")
    root=Path(__file__).resolve().parents[1]
    plan=read(bundle/("double-plan.json" if steps==3200 or progress else "plan.json"))
    if steps==3200 or progress:
        check(file_sha(bundle/"double-plan.json")=="9c7f83ce4b64b0c381b5c24ddfec147cc620930bef17e3c3259a034705766f64","Changed 3200-step plan")
        check(plan["parent_lock"]==double_collect.PARENT,"Changed parent")
    for path,digest in plan["sources"].items():
        check(file_sha(root/path)==digest,f"Source changed: {path}")
    visible={k:v for k,v in prefix.items() if k!="steps"}
    if not progress or "state" in visible:
        hybrid_study.hybrid_fit.validate(visible)
    model=read(bundle/"model.json")
    extra={}
    if progress:
        check(visible["architecture"] in hybrid_study.ARCHS and hybrid_study.hybrid_fit.number(visible["lr"]),
              "Expected a study architecture and a numeric peak learning rate")
        hybrid_study.hybrid_fit.vector(visible["loss"],5,"validation NLL")
        args=(model["means"],visible["lr"],visible["schedule"],visible["loss"])
        if method=="adaptive":
            from scripts.hybrid_adaptive import adaptive
            for name,sha in ADAPTIVE_SOURCES.items():
                check(file_sha(root/"scripts"/name)==sha,"Changed exploratory formula")
            fit=adaptive(*args)
            outputs={method:fit["prediction"]}
            extra=dict(effective_rate=fit["effective_lr"],shift_at_cutoff_updates=fit["shift_eighths"]*steps/160,
                       shift_limit_updates=fit["limit_eighths"]*steps/160,
                       study_evaluation="retrospective only, designed after seeing outcomes")
        else:
            outputs,fit=project(*args)
            key="joint" if method.startswith("joint_") else "clock" if method=="clock_decay" else "rate"
            extra=dict(effective_rate=fit[key]["lr"],shift_at_cutoff_updates=fit[key]["shift_steps"]*steps/1600,
                       study_evaluation="sealed at 20%" if steps==3200 else "offline prefix replay")
    else:
        outputs=runner.predict(model,read(bundle/"legacy.json"),visible)
    stride=steps//20
    return dict(method=method, architecture=prefix["architecture"], steps=steps,
                lr=prefix["lr"],schedule=prefix["schedule"],observations=list(range(0,stride*5,stride)),
                model_lock=double_collect.PARENT,**extra,
                forecast=[dict(step=t,nll=value,byte_perplexity=math.exp(value))
                          for t,value in zip(range(stride*5,steps+1,stride),outputs[method],strict=True)])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix",type=Path)
    parser.add_argument("--method",default="hybrid_primary")
    args=parser.parse_args()
    print(json.dumps(forecast(read(args.prefix),args.method),allow_nan=False,indent=2))

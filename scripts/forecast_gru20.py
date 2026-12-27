"""Run the exact frozen 20% loss-only forecaster with no checkpoint or target file."""
import argparse
import json
import math
from pathlib import Path

from scripts.transition_recheck import loss_only
from tdmodel.horizon_metrics import check, read
from tdmodel.meta_freeze import FUNCTIONS, PINNED, REPORT
from tdmodel.trajectory_collect import file_sha

ROOT = Path(__file__).resolve().parents[1]


def forecast(lr, schedule, losses):
    """Five byte-level validation NLLs (steps 0:160:40) in, sixteen forecasts out."""
    check(isinstance(losses, list) and len(losses) == 5, "Expected five validation losses")
    path = ROOT/REPORT/"centered.json"
    check(file_sha(path) == PINNED[path.name], "Frozen fit changed")
    check(all(file_sha(ROOT/p) == expected for p, expected in FUNCTIONS.items()), "Inference code changed")
    model = read(path)["predictor"]
    curve, base, shift = loss_only(model, lr, schedule, losses)
    return dict(method="frozen_20", cell="gru_large", steps=800, schedule=schedule, lr=lr,
                observation_steps=[0,40,80,120,160], shift_steps=shift, source_sha256=PINNED[path.name],
                forecast=[dict(step=t, nll=float(y), perplexity=math.exp(y), recipe_mean_nll=float(b))
                          for t,y,b in zip(range(200,801,40), curve, base, strict=True)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--schedule", choices=("flat","cosine"), required=True)
    parser.add_argument("--losses", nargs=5, type=float, required=True,
                        help="Validation NLL in nats per byte at 0, 40, 80, 120 and 160 steps")
    args = parser.parse_args()
    print(json.dumps(forecast(args.lr, args.schedule, args.losses), indent=2, allow_nan=False))

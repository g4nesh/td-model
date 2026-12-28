# Which learning rates should I finish?

Run the selector from the repository root with the project Python environment. It uses NumPy and the committed historical reports. It runs on CPU, makes no network calls and leaves training jobs alone.

```sh
.venv/bin/python -m scripts.shortlist --demo
.venv/bin/python -m scripts.shortlist --example > panel.json
.venv/bin/python -m scripts.shortlist panel.json --policy rp_local --finish 2
```

The example contains only the [R000 inputs](../reports/reversal-2026-12-27/issued.json) through 20% of training. Its four runs contributed to fitting. Use it to check formatting and execution. It cannot measure generalization.

## Choose a policy before starting

| Policy | Inputs available | How to choose | Training targets for two finalists |
|---|---|---|---:|
| `high_recipe` | Recipe only | Keep the highest rate and the top remaining rate from recipe retrieval. | 50% |
| `high_rp_local` | First 20% | Keep the highest rate and the top remaining rate from retrieval with curves. | 60% |
| `traj_progress` | First 20% | Rank all rates by their predicted final validation loss. | 60% |
| `rp_local` (default) | First 20% | Rank by retrieval with curves. | 60% |

For the two `high_` policies, the highest rate always appears first because the rule reserves a place for it. Both require `--finish 2`. Choose the winner by the better final validation result. We designed these two rules after reviewing the experiments. Their [retrospective comparison](../scripts/portfolio_anchors.py) also charges a second seed trained at the selected rate. This CLI budgets only the four-way decision on the first seed.

### Before any training

```sh
.venv/bin/python -m scripts.shortlist --policy high_recipe --example > recipes.json
.venv/bin/python -m scripts.shortlist recipes.json --policy high_recipe --finish 2 --json
```

Replace the four recipes with your own. Each candidate needs exactly the five recipe fields in the table below. Omit `train` and `validation` entirely. The model retrieves the historical four-rate response using planned passes, parameter count and duration, then transfers preferences by rate order. It reads no losses from your candidates, returns no trajectory forecasts and charges zero prefix targets. Run just the two selected candidates from scratch.

### After observing four prefixes

Replace all four entries in `panel.json`. Use one JSON object keyed by four distinct run names. Each name maps to an object with exactly seven fields.

| Field | Expected value |
|---|---|
| `steps` | Planned total updates, a positive multiple of 20 |
| `parameters` | Model parameter count |
| `train_bytes` | Number of bytes in the training subset, excluding validation and test text |
| `lr` | Positive peak learning rate, different for each candidate |
| `schedule` | `"cosine"` or `"flat"` |
| `train`, `validation` | Two lists of five mean negative log losses in nats per byte at 0%, 5%, 10%, 15% and 20% of the planned updates |

Keep the model, initialization, training stream, schedule, horizon and loss probes matched across rates. Evaluate the same fixed training and validation windows with dropout off. Save resumable checkpoints at 20%. The models assume **512 next-byte targets per update**. A different batch size, tokenizer or measurement cadence changes the task.

## Read the decision

The default `rp_local` ranks candidates by retrieving similar historical four-rate panels using recipe, gap and learning speed. The separate `traj_blend` model predicts the remaining 16 validation losses for each run. Those individual endpoint forecasts can disagree with the panel ranking. Use `--policy traj_blend` to select directly by forecasted final loss.

```sh
.venv/bin/python -m scripts.shortlist --list-policies
.venv/bin/python -m scripts.shortlist panel.json --policy early --finish 1
.venv/bin/python -m scripts.shortlist panel.json --policy rp_local_recipe --finish 2
.venv/bin/python -m scripts.shortlist panel.json --policy traj_blend --finish 2 --json
.venv/bin/python -m scripts.shortlist panel.json --policy traj_progress --finish 1 --json
.venv/bin/python -m scripts.shortlist panel.json --policy high_rp_local --finish 2
```

Compare against `early` (lowest validation loss at 20%) and `rp_local_recipe` (retrieval without curves). A fixed pair such as `rp_fixed_13` chooses the first and third smallest rates. The historical four-rate grid used 0.00167, 0.00260, 0.00410 and 0.00640 under cosine decay. The default policy transfers by **rate order**, so changing this grid can change the meaning of the recommendation. Fix your policy before inspecting outcomes.

The JSON output includes `recommended`, `ranking` and per-run `forecasts`. Each `future` array lines up with `future_percent` from 25 through 100. With `--policy traj_progress`, both the forecast and ranking use the progress model. It has no calibrated bands. All other prefix policies display the `traj_blend` forecast with `lower` and `upper` arrays. Those bands add and subtract the historical 90th percentile of absolute errors at each horizon, estimated by leaving one book out at a time. Coverage on a new domain and simultaneous coverage over the full path are unknown. Treat the shortlist as a hypothesis. Compare the finalists at the planned horizon and keep test data separate.

## Account for training work

With four prefixes already measured and exact resume, completing one run costs 40% of exhaustive training targets in total. Completing two costs 60%. The budget lists prefix work already spent, remaining work and their sum. A static rule chosen before starting could instead run only the finalists. Add `--usd-per-million-targets 0.01` to see a projection using an **illustrative** price, replacing 0.01 with your own measured rate. Validation, checkpoint I/O, fitting, inference and idle time are extra. No measured GPU saving follows from the target counts alone.

## Reuse a fitted bundle

```python
import json
from pathlib import Path
from scripts import shortlist

model = shortlist.fit()  # Fit once and reuse for multiple panels.
panel = json.loads(Path("panel.json").read_text())
decision = shortlist.predict(model, panel, policy="rp_local", finish=2)
for run in decision["recommended"]:
    print(run, decision["forecasts"][run]["final"])
```

Both the fitted bundle and the decision are JSON-serializable. The [ranking model](../tdmodel/rate_portfolio.py) and [trajectory model](../tdmodel/portfolio_trajectory.py) record historical hashes. Preserve the corresponding code revision with each bundle.

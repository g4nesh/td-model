# Does one required search pay for the next 23?

This is a prospective, finite-campaign replication of the [one-book replay](../reports/matched-2026-12-30/README.md). The architecture and diagnostic default were chosen using that study. Success here would support reuse within this particular search space. A useful policy must also justify itself against a known good recipe.

## Decision and controls

Use the frozen catalog order, alternating fiction and nonfiction. Each work is one requested model. The first work is a real deliverable. No separate development data, ranks or unpaid calibration jobs are available. Pick the lowest validation cross-entropy over recipes, steps and averaging windows, with ties resolved by lower menu index, earlier step, then shorter window. Lock every pick before scoring its held-out test. No test outcome enters a later decision.

| Arm | Recipes on job 1 | Recipes on later jobs |
|---|---|---|
| Pilot, primary | Six, with the winning recipe locked before test | That recipe alone, choosing the checkpoint anew |
| Fixed pair | 0, 5 | 0, 5 |
| Six | 0 through 5 | 0 through 5 |
| Known default, diagnostic | 2 | 2 |

Menu indices 0 and 1 use Adam, decay 0.0001 and rates 0.0002 and 0.00055. Indices 2 and 3 use AdamW, decay 0.075 and rates 0.00075 and 0.0026. Indices 4 and 5 use AdamW, decay 0.2 and rates 0.00175 and 0.0031. Each arm trains separately with the same job seed, split and GPU. Use the existing 71,253,504-parameter GELU byte Transformer, 10 blocks, width 768, 32 sequences of 64 targets per step, up to 1,600 steps. Evaluate every 80 steps. Stop after two checks without a new best raw validation result, excluding step zero. Also score the trailing two and three snapshots when available. Averaging never affects live updates.

## Budget and interpretation

Main uses 24 new works, 180,000 training bytes each, one fresh seed per work. Stress uses 60,000 bytes, different seeds and a separate pilot, reusing the last 12 works starting from the 14th and wrapping to the 13th. Stress changes several factors and is descriptive. Do not pool it with main. After main, admit pairs of stress jobs while less than 5,610 seconds have elapsed since the queue began. Complete admitted pairs. Report the number admitted even if zero. The order is fixed before any training. No outcome-based stopping. Profiles use synthetic data on both GPUs and must pass exact restore, sibling isolation and cross-device checks first.

Count every fit, training target and evaluation target, including all candidates discarded. Compare sums of separately timed active GPU-worker seconds from routing and data loading through setup, training, checkpoint selection, test and synchronization. A waiting worker and common infrastructure are outside policy time. Report monitored wall time separately. Cost estimates allocate half the two-device rental price per active GPU-hour. This measures search through deployment evaluation, with no additional retrain, pretraining, external model calls or assumed hypothetical savings.

For the primary claim the pilot must use at most half of both active seconds and training targets of **each** reference and have no increase in the equally weighted mean test loss in nats per byte against either. Also report individual losses, worse counts, weight identity, and the first cumulative job meeting the threshold. Compare against the default independently. One shared first job makes each campaign a single observation of calibration quality. No population-level significance claim. Inspect failures and charge any repeated work before making a cost claim.

## Execution

Run the text overlap audit on the Mac, commit the sources, then run the following once.

```sh
python -B -m scripts.firstjob_queue freeze
python -B -m scripts.firstjob_stage runs/firstjob-locked.zip
```

Verify the ZIP digest in a clean GPU project. Extract, reconstruct the splits with `python -B -m scripts.firstjob_text`, run the staged tests, then run `python -B -m scripts.firstjob_queue run`. Record 15-second device telemetry and retain the queue log. Export after writers close using `scripts.firstjob_transport export`. Receive with the independent transfer digest, re-audit, then pack and verify. Run `python -B -m scripts.firstjob_report --pod-usd-per-hour 4.39` on the Mac.

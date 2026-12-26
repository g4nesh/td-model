# When the next run is bigger

**A validation split should simulate the jump in size.** The four new methods were scored on the same previously examined public Marin C4 trajectories as the [earlier pilot](../forecasting-pilot-2026-12-26/README.md). These are retrospective diagnostics. All observed histories end by 5%. We supply recorded size, training recipe, token budget and requested horizon. The last published point may differ from planned completion. Token consumption at a query is approximated in proportion to step count.

## Without any completed 1.2B runs

Train on 768 smaller runs. The 260 development runs have the same three sizes as training. The 38 evaluation runs form 23 conservative groups at 1.209B parameters. MAE below is in C4 validation nats per token, averaging within each group and then over groups. The two hit columns count individual runs within 5% relative perplexity.

| Method | Five-query MAE | Final MAE | Final hits | All five |
|---|---:|---:|---:|---:|
| Archived raw configuration trees | .12128 | .15351 | 0 | 0 |
| Archived raw prefix trees | .12379 | .14863 | 1 | 0 |
| Archived progress, configuration | .12051 | .13083 | 0 | 0 |
| Archived progress, prefix | .12542 | .13802 | 0 | 0 |
| Log-linear ridge | .05615 | .08791 | 4 | 1 |
| Predict improvement from cutoff | .05600 | .08772 | 4 | 1 |
| Nearest smaller runs, normalized drop | .14751 | .13602 | 4 | 2 |
| Size and token power law with recipe residuals | .03812 | .04721 | 27 | 9 |

The nearest-run rule won among the new methods on development endpoint MAE (.0264). At a familiar size it can retrieve neighbors of that same size. At 1.2B its largest available donor has 537M parameters. The archived progress plus prefix method would have won a selection across all eight, but overshot the held-size endpoints by .1364 on average. The two linear methods are closely related reparameterizations. Their agreement is weak evidence for independent mechanisms.

The scaling law uses the training plan alone, without early loss values. It can continue the size trend beyond the observed range. Its mean signed endpoint error was −.0364 and six endpoints were within 1%. Its first-query MAE was .0783. Three training sizes leave the fitted exponents weakly constrained, and duration, optimizer and budget are partly confounded with size. The result supports testing this method on a fresh larger size.

**Selection diagnostic designed after the initial results.** Within the original training set only, train on 579 runs at 135M and 302M and validate on 189 at 537M. No group crosses that boundary. Endpoint MAE was .03213 for scaling, .04098 for improvement, .04103 for log-linear and .05599 for retrieval. This check picks scaling among the four new methods. It is one retrospective scale transition. It cannot turn the already seen 1.2B evaluation into a fresh test.

On the separate familiar-size partition (592 train, 280 development, 194 evaluation), archived progress plus prefix won with .01000 final MAE and 188/194 endpoint hits. Scaling scored .03859 and 149/194. All four new methods lost on that partition.

## How much does one completed target-size run buy?

For each query, compute the mean of measured loss minus predicted loss on a few completed calibration runs. Add that offset to predictions for other runs. Compare against copying the mean measured donor curve. Query alignment is by evaluation index at approximately the same fractional progress. This requires target-size outcomes and answers a separate question.

**Fixed panel.** Rank groups by a deterministic hash of their identifiers and pick one run per group by the same procedure. The first three happened to be 24B-token AdamW runs. Remove those groups from all scores, even for the zero and one donor cases. This leaves 35 targets in 20 groups. No target group supplies its own correction.

| Method | Completed donors | Five-query MAE | Final MAE | Final hits | All five |
|---|---:|---:|---:|---:|---:|
| Progress plus prefix | 0 | .12694 | .13953 | 0 | 0 |
| Size and token law | 0 | .03894 | .04627 | 25 | 9 |
| Progress plus prefix | 1 | .02343 | .01977 | 25 | 20 |
| Progress plus prefix | 3 | .02489 | .01962 | 25 | 18 |
| Progress, configuration only | 3 | .02425 | .02043 | 25 | 20 |
| Mean donor curve | 3 | .04379 | .03026 | 22 | 15 |

The fixed set gave a large offset correction. On these targets, adding two more donors barely moved endpoint MAE and reduced the all-five hit count. The similar configuration-only performance limits what we can attribute to observing the prefix.

**Sensitivity to donor choice.** For each target group independently, sample other groups without replacement, then one run per group, 256 draws with seed 20261226. These averages use all 38 targets. They estimate expected performance for random donors. Different targets can have different donors, so a single deployment using three fixed runs need not match them.

| Completed runs per target | Progress plus prefix final MAE | Group-balanced final hits | All five | Mean donor final MAE |
|---:|---:|---:|---:|---:|
| 0 | .13802 | 0% | 0% | — |
| 1 | .0288 | 76.1% | 48.0% | .0445 |
| 3 | .0259 | 82.8% | 55.1% | .0412 |
| 6 | .0236 | 85.9% | 65.2% | .0386 |
| 12 | .0215 | 85.8% | 68.8% | .0366 |

The strongest practical lead is a shared systematic error that can be estimated from a few runs at the new scale. Repeat with a new model family, a fixed calibration set and a sealed evaluation set before estimating any savings. A larger collection of random draws does not add independent models or groups.

[Full method results](marin-summary.json) · [Independent reload and scoring audit](marin-audit.json) · [Training-only selection and resampling](size-transfer.json) · [Fixed panel, IDs and offsets](fixed-anchors.json)

The CPU runner saved all eight original fits and four training-only fits. The audit reloaded eight models, checked the four archived controls in each panel, and reproduced 6,176 prediction rows. The fixed-panel runner also reconstructed every random calibration prediction and checked all donor exclusions. The snapshot retains donor indices, predictions and measurement grids. Only load trusted model artifacts.

```sh
H=runs/horizon-pilot-2026-12-26
.venv/bin/python -m scripts.verify_marin_extrapolation --run "$H/marin"
# To rerun into a fresh directory after restoring the archived inputs
.venv/bin/python -m scripts.marin_extrapolation --output new-marin
.venv/bin/python -m scripts.marin_transfer_checks new-marin new-transfer
.venv/bin/python -m scripts.marin_fixed_anchors new-transfer new-fixed
```

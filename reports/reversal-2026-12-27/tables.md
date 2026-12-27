# Matched selection, failure modes and costs

[Interpretation](README.md) · [Interactive replay](explorer.html) · [Original protocol](../../scripts/reversal.md)

The primary blend was fixed before training. All 19 policies were sealed before the remaining 80% of training. Tables follow the frozen policy order. Uniform averages every possible selection. Within a column, smaller losses and regret are better. Counts of winning rates go in the opposite direction.

## Finish one of four

Mean validation loss and excess over the best of four, in nats per byte. Wins count menus retaining the minimum among 32. For two finalists, deploy the one with lower final probe loss. Dense regret rechecks the same deployed rate on the full validation split. Best-step regret uses the minimum logged loss across all prefixes and retained continuations against the minimum across all four complete curves. Its use of the same validation data for selection and scoring favors optimistic estimates. Excess perplexity averages exp(regret) − 1 within each menu before aggregation.

| Policy | Final loss | Regret | Wins | Dense regret | Best-step regret | Excess perplexity |
|---|---:|---:|---:|---:|---:|---:|
| Reversal blend · primary | 1.72454 | 0.02788 | 17 | 0.02494 | 0.02828 | 3.01% |
| Gap ratio | 1.71979 | 0.02313 | 16 | 0.02185 | 0.02345 | 2.46% |
| 75% gap ratio + 25% Qwen | 1.71454 | 0.01788 | 18 | 0.01727 | 0.01822 | 1.87% |
| Qwen3-14B alone | 1.73261 | 0.03595 | 9 | 0.03757 | 0.01514 | 3.78% |
| Lowest validation at 20% | 1.72962 | 0.03296 | 12 | 0.03627 | 0.01177 | 3.47% |
| Fixed exposure rule | 1.72189 | 0.02523 | 22 | 0.02301 | 0.02570 | 2.75% |
| Reversal · ridge | 1.71765 | 0.02098 | 18 | 0.01899 | 0.02126 | 2.23% |
| Reversal · neighbors | 1.71954 | 0.02288 | 18 | 0.02073 | 0.02334 | 2.43% |
| Reversal · interpolation | 1.73510 | 0.03844 | 14 | 0.03529 | 0.03882 | 4.11% |
| Reversal · train plus gap | 1.71052 | 0.01386 | 14 | 0.01271 | 0.00838 | 1.42% |
| Reversal · recipe only | 1.72474 | 0.02808 | 16 | 0.02598 | 0.02868 | 3.03% |
| Reversal · without train loss | 1.73181 | 0.03515 | 12 | 0.03210 | 0.03562 | 3.75% |
| Reversal · without exposure | 1.70627 | 0.00961 | 19 | 0.00838 | 0.00783 | 0.98% |
| Gap ridge · without speed | 1.71683 | 0.02017 | 11 | 0.02018 | 0.01419 | 2.08% |
| Reversal + 0.05 × risk | 1.72782 | 0.03115 | 16 | 0.02815 | 0.03168 | 3.35% |
| Reversal + 0.15 × risk | 1.73163 | 0.03496 | 15 | 0.03207 | 0.03549 | 3.74% |
| 25% reversal + 75% Qwen | 1.73203 | 0.03537 | 11 | 0.03689 | 0.01455 | 3.72% |
| 50% reversal + 50% Qwen | 1.71742 | 0.02076 | 17 | 0.01938 | 0.01457 | 2.15% |
| 75% reversal + 25% Qwen | 1.72143 | 0.02476 | 16 | 0.02142 | 0.02526 | 2.66% |
| Uniform | 1.74035 | 0.04369 | 8 | 0.04335 | 0.03061 | 4.62% |

## Paired difference with 1 finisher

Primary blend minus control. Negative favors the blend. Wins, ties and losses compare the selected final NLL in all 32 menus. The 95% ranges resample 16 settings after averaging seeds, 10,000 draws. The two books recur across settings, so these are descriptive stability checks.

| Control | Mean difference | 95% range | Wins | Ties | Losses | Dense difference | Best-step difference |
|---|---:|---:|---:|---:|---:|---:|---:|
| Lowest validation at 20% | -0.00508 | -0.04314 to 0.03615 | 15 | 5 | 12 | -0.01133 | 0.01652 |
| Fixed exposure rule | 0.00265 | -0.00231 to 0.00712 | 5 | 17 | 10 | 0.00192 | 0.00259 |
| 75% gap ratio + 25% Qwen | 0.01000 | -0.00619 to 0.03651 | 7 | 18 | 7 | 0.00766 | 0.01007 |
| Gap ratio | 0.00475 | -0.00591 to 0.02032 | 7 | 20 | 5 | 0.00309 | 0.00483 |
| Qwen3-14B alone | -0.00807 | -0.04543 to 0.03241 | 17 | 3 | 12 | -0.01263 | 0.01315 |
| Uniform | -0.01581 | -0.04286 to 0.01536 | 24 | 0 | 8 | -0.01841 | -0.00233 |

## Finish two of four

Mean validation loss and excess over the best of four, in nats per byte. Wins count menus retaining the minimum among 32. For two finalists, deploy the one with lower final probe loss. Dense regret rechecks the same deployed rate on the full validation split. Best-step regret uses the minimum logged loss across all prefixes and retained continuations against the minimum across all four complete curves. Its use of the same validation data for selection and scoring favors optimistic estimates. Excess perplexity averages exp(regret) − 1 within each menu before aggregation.

| Policy | Final loss | Regret | Wins | Dense regret | Best-step regret | Excess perplexity |
|---|---:|---:|---:|---:|---:|---:|
| Reversal blend · primary | 1.70533 | 0.00866 | 20 | 0.00597 | 0.00861 | 0.89% |
| Gap ratio | 1.70115 | 0.00449 | 22 | 0.00361 | 0.00469 | 0.45% |
| 75% gap ratio + 25% Qwen | 1.70087 | 0.00421 | 23 | 0.00336 | 0.00437 | 0.43% |
| Qwen3-14B alone | 1.72461 | 0.02795 | 18 | 0.03172 | 0.00760 | 2.95% |
| Lowest validation at 20% | 1.72085 | 0.02419 | 21 | 0.02661 | 0.00625 | 2.56% |
| Fixed exposure rule | 1.70329 | 0.00663 | 27 | 0.00506 | 0.00656 | 0.68% |
| Reversal · ridge | 1.70105 | 0.00438 | 23 | 0.00288 | 0.00408 | 0.44% |
| Reversal · neighbors | 1.70407 | 0.00741 | 24 | 0.00501 | 0.00733 | 0.76% |
| Reversal · interpolation | 1.70918 | 0.01252 | 14 | 0.00912 | 0.01259 | 1.28% |
| Reversal · train plus gap | 1.69712 | 0.00046 | 31 | 0.00007 | 0.00035 | 0.05% |
| Reversal · recipe only | 1.70329 | 0.00663 | 27 | 0.00506 | 0.00656 | 0.68% |
| Reversal · without train loss | 1.70674 | 0.01008 | 17 | 0.00689 | 0.01015 | 1.03% |
| Reversal · without exposure | 1.69785 | 0.00119 | 27 | 0.00014 | 0.00109 | 0.12% |
| Gap ridge · without speed | 1.69825 | 0.00159 | 25 | 0.00133 | 0.00174 | 0.16% |
| Reversal + 0.05 × risk | 1.70620 | 0.00953 | 18 | 0.00661 | 0.00961 | 0.97% |
| Reversal + 0.15 × risk | 1.70697 | 0.01031 | 17 | 0.00717 | 0.01038 | 1.05% |
| 25% reversal + 75% Qwen | 1.72566 | 0.02899 | 19 | 0.03252 | 0.00871 | 3.06% |
| 50% reversal + 50% Qwen | 1.70489 | 0.00823 | 22 | 0.00711 | 0.00631 | 0.84% |
| 75% reversal + 25% Qwen | 1.70430 | 0.00763 | 24 | 0.00543 | 0.00756 | 0.78% |
| Uniform | 1.71332 | 0.01666 | 16 | 0.01684 | 0.00962 | 1.72% |

## Paired difference with 2 finishers

Primary blend minus control. Negative favors the blend. Wins, ties and losses compare the selected final NLL in all 32 menus. The 95% ranges resample 16 settings after averaging seeds, 10,000 draws. The two books recur across settings, so these are descriptive stability checks.

| Control | Mean difference | 95% range | Wins | Ties | Losses | Dense difference | Best-step difference |
|---|---:|---:|---:|---:|---:|---:|---:|
| Lowest validation at 20% | -0.01553 | -0.04169 to 0.00726 | 11 | 9 | 12 | -0.02064 | 0.00235 |
| Fixed exposure rule | 0.00203 | 0.00032 to 0.00439 | 0 | 25 | 7 | 0.00091 | 0.00205 |
| 75% gap ratio + 25% Qwen | 0.00446 | -0.00118 to 0.01299 | 5 | 17 | 10 | 0.00261 | 0.00424 |
| Gap ratio | 0.00417 | -0.00128 to 0.01261 | 4 | 20 | 8 | 0.00236 | 0.00392 |
| Qwen3-14B alone | -0.01929 | -0.04727 to 0.00519 | 12 | 8 | 12 | -0.02575 | 0.00101 |
| Uniform | -0.00799 | -0.01918 to 0.00388 | 21 | 0 | 11 | -0.01087 | -0.00102 |

## Which settings were hard?

One finisher. Each row averages 16 menus in the indicated half of the design. Absolute excess loss is relative to that menu’s best final validation loss.

| Subset | Blend | Gap ratio | 75% ratio + Qwen | Qwen | Early | Exposure | Metadata only |
|---|---:|---:|---:|---:|---:|---:|---:|
| architecture causal_mixer | 0.04813 | 0.03322 | 0.02272 | 0.01063 | 0.00692 | 0.04958 | 0.04958 |
| architecture ema_ssm | 0.00763 | 0.01304 | 0.01304 | 0.06127 | 0.05900 | 0.00089 | 0.00658 |
| dataset middle | 0.03244 | 0.01671 | 0.00594 | 0.03508 | 0.03526 | 0.02918 | 0.03223 |
| dataset moby | 0.02332 | 0.02955 | 0.02981 | 0.03683 | 0.03066 | 0.02128 | 0.02393 |
| passes 20 | 0.04525 | 0.03240 | 0.02225 | 0.06480 | 0.06192 | 0.04912 | 0.04912 |
| passes 5 | 0.01051 | 0.01386 | 0.01350 | 0.00711 | 0.00400 | 0.00135 | 0.00704 |
| steps 2560 | 0.04763 | 0.03903 | 0.02827 | 0.04563 | 0.04004 | 0.04434 | 0.04887 |
| steps 5120 | 0.00814 | 0.00723 | 0.00749 | 0.02627 | 0.02588 | 0.00613 | 0.00729 |

## When did switching help?

Counts among 32 menus. A large loss is more than 0.01 nats per byte above the best rate. A fix moves a losing early leader within that margin. A new large loss does the reverse. Overfit counts are for the chosen candidate. This is a supplementary diagnosis of the frozen decisions.

| Rule | Switched | Improved | Worsened | Fixed | New large loss | Picked overfit |
|---|---:|---:|---:|---:|---:|---:|
| Reversal blend · primary | 27 | 15 | 12 | 10 | 6 | 0 |
| Gap ratio | 22 | 12 | 10 | 11 | 6 | 0 |
| 75% gap ratio + 25% Qwen | 18 | 11 | 7 | 10 | 6 | 0 |
| Qwen3-14B alone | 9 | 1 | 8 | 1 | 4 | 1 |
| Lowest validation at 20% | 0 | 0 | 0 | 0 | 0 | 1 |
| Fixed exposure rule | 18 | 13 | 5 | 10 | 3 | 0 |
| Reversal · ridge | 23 | 14 | 9 | 11 | 7 | 0 |
| Reversal · neighbors | 24 | 13 | 11 | 10 | 6 | 0 |
| Reversal · interpolation | 30 | 13 | 17 | 10 | 11 | 0 |
| Reversal · train plus gap | 18 | 13 | 5 | 6 | 3 | 0 |
| Reversal · recipe only | 22 | 12 | 10 | 10 | 7 | 0 |
| Reversal · without train loss | 28 | 12 | 16 | 9 | 12 | 0 |
| Reversal · without exposure | 22 | 15 | 7 | 11 | 6 | 0 |
| Gap ridge · without speed | 15 | 10 | 5 | 3 | 3 | 0 |
| Reversal + 0.05 × risk | 27 | 14 | 13 | 10 | 8 | 0 |
| Reversal + 0.15 × risk | 28 | 14 | 14 | 10 | 9 | 0 |
| 25% reversal + 75% Qwen | 7 | 1 | 6 | 1 | 3 | 1 |
| 50% reversal + 50% Qwen | 18 | 11 | 7 | 6 | 4 | 0 |
| 75% reversal + 25% Qwen | 25 | 14 | 11 | 10 | 7 | 0 |

## Loss by exposure and rate

Each row averages 16 matched runs. A negative training change means the training loss fell from the 20% cutoff. Events meet both endpoint inequalities. Alerts are primary risks at or above 0.5.

| Passes | Peak rate | Validation at 20% | Final validation | Training change | Events | Alerts |
|---|---:|---:|---:|---:|---:|---:|
| 5 | 0.00167 | 2.13426 | 1.68468 | -0.50937 | 0 | 0 |
| 5 | 0.0026 | 2.06025 | 1.62544 | -0.51137 | 0 | 0 |
| 5 | 0.0041 | 2.00057 | 1.60280 | -0.47843 | 0 | 0 |
| 5 | 0.0064 | 1.96880 | 1.60142 | -0.43901 | 0 | 0 |
| 20 | 0.00167 | 2.18099 | 1.84806 | -0.62073 | 0 | 0 |
| 20 | 0.0026 | 2.11292 | 1.84325 | -0.67590 | 0 | 8 |
| 20 | 0.0041 | 2.06894 | 1.85632 | -0.69148 | 2 | 8 |
| 20 | 0.0064 | 2.04187 | 1.86086 | -0.65464 | 1 | 8 |

## Run-level overfitting

3 of 128 positive (2.3%). Final training loss below its 20% value and final validation loss above its 20% value by more than 0.01. Classification uses risk ≥ 0.5. Brier is the mean squared probability error. MAE is absolute error in the final validation forecast. AP is average precision, with tied scores grouped. TP and FP count true and false alerts, FN counts misses.

| Model | TP | FP | FN | Accuracy | AP | Brier | MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Reversal blend · primary | 3 | 21 | 0 | 0.83594 | 0.17778 | 0.10150 | 0.14960 |
| Reversal · interpolation | 3 | 21 | 0 | 0.83594 | 0.12500 | 0.14495 | 0.18482 |
| Reversal · recipe only | 3 | 17 | 0 | 0.86719 | 0.25000 | 0.08931 | 0.17965 |
| Reversal · neighbors | 3 | 21 | 0 | 0.83594 | 0.48889 | 0.10725 | 0.17292 |
| Reversal · without exposure | 0 | 2 | 3 | 0.96094 | 0.13714 | 0.02883 | 0.06834 |
| Reversal · ridge | 2 | 12 | 1 | 0.89844 | 0.15962 | 0.04909 | 0.08043 |
| Reversal · train plus gap | 0 | 11 | 3 | 0.89062 | 0.07962 | 0.08091 | 0.07756 |
| Reversal · without train loss | 3 | 14 | 0 | 0.89062 | 0.34074 | 0.09320 | 0.15166 |

## Loss of the early lead

15 of 32 positive (46.9%). The early leader finishes more than 0.01 nats per byte above the winner. Classify by the same threshold on the predicted disadvantage. The disadvantage is a loss difference, so it has no probability score. AP is average precision, with tied scores grouped. TP and FP count true and false alerts, FN counts misses.

| Model | TP | FP | FN | Accuracy | AP |
|---|---:|---:|---:|---:|---:|
| Reversal blend · primary | 15 | 10 | 0 | 0.68750 | 0.90396 |
| Reversal · interpolation | 15 | 13 | 0 | 0.59375 | 0.90491 |
| Reversal · recipe only | 13 | 5 | 2 | 0.78125 | 0.72820 |
| Reversal · neighbors | 14 | 7 | 1 | 0.75000 | 0.88010 |
| Reversal · without exposure | 12 | 7 | 3 | 0.68750 | 0.76147 |
| Reversal · ridge | 12 | 6 | 3 | 0.71875 | 0.82653 |
| Reversal · train plus gap | 11 | 6 | 4 | 0.68750 | 0.84405 |
| Reversal · without train loss | 15 | 10 | 0 | 0.68750 | 0.88376 |

## Supplementary timing test

First i in 5..19 with validation > V20 + .01 and training < T20 at BOTH i and i+1. Index i denotes 5*i percent. Confirmation requires the next observation. Later recovery is allowed. Exploratory. Mean Brier weights 15 cumulative event thresholds equally. Timing compares each conditional median only on true events with nonzero predicted event probability. Timing alone ignores false alarms and may include low-confidence predictions. Times are percentage points of the total training budget. Lower Brier scores are better.

| Model | Mean Brier | Terminal Brier | Mean risk | Timed cases | Conditional MAE | Within 5 points |
|---|---:|---:|---:|---:|---:|---:|
| constant_hazard | 0.00145 | 0.00388 | 0.06226 | 0 | — | — |
| historical | 0.00163 | 0.00391 | 0.06250 | 0 | — | — |
| paired | 0.05509 | 0.12154 | 0.16518 | 0 | — | — |
| static | 0.05798 | 0.13433 | 0.19840 | 0 | — | — |

## Projected operating cost

Per 32 menus. Direct rules skip the unselected starts. These are lower-budget alternatives to the equal-prefix comparison. The illustrative score inherits the earlier study’s weights. Mean regret and exp(regret)-1 across menus. Uniform is the exact expectation. Matched training time assigns measured wave GPU seconds proportional to steps, then charges all prefixes and the selected fraction of continuation time. Direct rules skip unused starts. Add measured warm Qwen query seconds once to Qwen and all fusions. Tokens sum across panels. Score is mean 0.6 times regret / expected uniform-one regret (zero when tied), plus 0.3 times GPU fraction of exhaustive per menu, plus 0.1 times raw Qwen token fraction. Lower is better. USD assumes pair price divided by 7200 per GPU second. This excludes setup, history, CPU, idle, loading, warmup and dense audit. Projections assume equal utilization under pruning.

| Policy | Finish | Training targets | LLM tokens | GPU seconds | USD | Score |
|---|---:|---:|---:|---:|---:|---:|
| Reversal blend · primary | 1 | 100,663,296 | 0 | 947.6 | 0.578 | 0.53192 |
| Gap ratio | 1 | 100,663,296 | 0 | 947.6 | 0.578 | 0.59068 |
| 75% gap ratio + 25% Qwen | 1 | 100,663,296 | 88,256 | 962.6 | 0.587 | 0.65782 |
| Qwen3-14B alone | 1 | 100,663,296 | 88,256 | 962.6 | 0.587 | 0.66522 |
| Lowest validation at 20% | 1 | 100,663,296 | 0 | 947.6 | 0.578 | 0.51663 |
| Fixed exposure rule | 1 | 100,663,296 | 0 | 947.6 | 0.578 | 0.50675 |
| Reversal · ridge | 1 | 100,663,296 | 0 | 947.6 | 0.578 | 0.49048 |
| Reversal · neighbors | 1 | 100,663,296 | 0 | 947.6 | 0.578 | 0.53836 |
| Reversal · interpolation | 1 | 100,663,296 | 0 | 947.6 | 0.578 | 0.78802 |
| Reversal · train plus gap | 1 | 100,663,296 | 0 | 947.6 | 0.578 | 0.29333 |
| Reversal · recipe only | 1 | 100,663,296 | 0 | 947.6 | 0.578 | 0.58846 |
| Reversal · without train loss | 1 | 100,663,296 | 0 | 947.6 | 0.578 | 0.84097 |
| Reversal · without exposure | 1 | 100,663,296 | 0 | 947.6 | 0.578 | 0.29985 |
| Gap ridge · without speed | 1 | 100,663,296 | 0 | 947.6 | 0.578 | 0.46076 |
| Reversal + 0.05 × risk | 1 | 100,663,296 | 0 | 947.6 | 0.578 | 0.68488 |
| Reversal + 0.15 × risk | 1 | 100,663,296 | 0 | 947.6 | 0.578 | 0.78267 |
| 25% reversal + 75% Qwen | 1 | 100,663,296 | 88,256 | 962.6 | 0.587 | 0.64297 |
| 50% reversal + 50% Qwen | 1 | 100,663,296 | 88,256 | 962.6 | 0.587 | 0.53314 |
| 75% reversal + 25% Qwen | 1 | 100,663,296 | 88,256 | 962.6 | 0.587 | 0.60829 |
| Uniform | 1 | 100,663,296 | 0 | 947.6 | 0.578 | 0.72109 |
| Direct exposure | 1 | 62,914,560 | 0 | 586.9 | 0.358 | 0.46065 |
| Direct metadata | 1 | 62,914,560 | 0 | 586.9 | 0.358 | 0.54237 |
| Direct uniform | 1 | 62,914,560 | 0 | 586.9 | 0.358 | 0.67500 |
| Exhaustive | 4 | 251,658,240 | 0 | 2347.6 | 1.431 | 0.30000 |
| Reversal blend · primary | 2 | 150,994,944 | 0 | 1414.3 | 0.862 | 0.32602 |
| Gap ratio | 2 | 150,994,944 | 0 | 1414.3 | 0.862 | 0.29392 |
| 75% gap ratio + 25% Qwen | 2 | 150,994,944 | 88,256 | 1429.3 | 0.871 | 0.38599 |
| Qwen3-14B alone | 2 | 150,994,944 | 88,256 | 1429.3 | 0.871 | 0.56861 |
| Lowest validation at 20% | 2 | 150,994,944 | 0 | 1414.3 | 0.862 | 0.41282 |
| Fixed exposure rule | 2 | 150,994,944 | 0 | 1414.3 | 0.862 | 0.25758 |
| Reversal · ridge | 2 | 150,994,944 | 0 | 1414.3 | 0.862 | 0.25534 |
| Reversal · neighbors | 2 | 150,994,944 | 0 | 1414.3 | 0.862 | 0.27762 |
| Reversal · interpolation | 2 | 150,994,944 | 0 | 1414.3 | 0.862 | 0.39092 |
| Reversal · train plus gap | 2 | 150,994,944 | 0 | 1414.3 | 0.862 | 0.19750 |
| Reversal · recipe only | 2 | 150,994,944 | 0 | 1414.3 | 0.862 | 0.25758 |
| Reversal · without train loss | 2 | 150,994,944 | 0 | 1414.3 | 0.862 | 0.36271 |
| Reversal · without exposure | 2 | 150,994,944 | 0 | 1414.3 | 0.862 | 0.21372 |
| Gap ridge · without speed | 2 | 150,994,944 | 0 | 1414.3 | 0.862 | 0.23800 |
| Reversal + 0.05 × risk | 2 | 150,994,944 | 0 | 1414.3 | 0.862 | 0.34913 |
| Reversal + 0.15 × risk | 2 | 150,994,944 | 0 | 1414.3 | 0.862 | 0.36316 |
| 25% reversal + 75% Qwen | 2 | 150,994,944 | 88,256 | 1429.3 | 0.871 | 0.55837 |
| 50% reversal + 50% Qwen | 2 | 150,994,944 | 88,256 | 1429.3 | 0.871 | 0.42248 |
| 75% reversal + 25% Qwen | 2 | 150,994,944 | 88,256 | 1429.3 | 0.871 | 0.39798 |
| Uniform | 2 | 150,994,944 | 0 | 1414.3 | 0.862 | 0.39575 |
| Direct exposure | 2 | 125,829,120 | 0 | 1173.8 | 0.716 | 0.22685 |
| Direct metadata | 2 | 125,829,120 | 0 | 1173.8 | 0.716 | 0.22685 |
| Direct uniform | 2 | 125,829,120 | 0 | 1173.8 | 0.716 | 0.36502 |

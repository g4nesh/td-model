# What is an early learning curve worth?

[Short proposal](../../paper/proposal.pdf) · [Detailed report](../../paper/technical-report.pdf) · [Editable sources](../../paper/README.md) · [Offline explorer](explorer.html) · [Selector CLI](../../docs/shortlist.md) · [Reproduce](../../docs/portfolio-replay.md) · [Raw archive](https://github.com/g4nesh/td-model/releases/tag/portfolio-2026-12-27)

**Recommendation.** Test the predictor as an assistant for teams that repeat learning-rate sweeps. Keep the largest of four rates and use similar historical curves to propose a second finalist. Compare with the cheaper variant that picks its second candidate before training. This recommendation comes from a retrospective replay. The evidence for precise simulation or automatic stopping is weak.

## What was measured

We completed 640 new byte-level language-model trainings on two A100s, organized into 160 four-way learning-rate comparisons. For a given seed the four rates shared initialization and batch stream. Repetitions, neighboring checkpoints and the 11,248 issued ranking decisions are correlated. The six series cover 72 base settings by the study's grouping, with both E grids counted together. They draw on six texts and four small architectures with 346,880 to 914,304 parameters. They cannot establish transfer to large language models.

We used 512 byte targets per step and cosine schedules with peak rates .00167, .00260, .00410 and .00640, rescaled in E. Each run supplied fixed probes at 0%, 5%, 10%, 15% and 20%. The issue record and rankings were sealed before any continuation in that series. After each pair finished, we also completed the other two rates and evaluated a separate test partition for all four. No candidate was excluded. Each link below opens all rankings and budgets for that series.

| Series | Change | Steps | Nominal passes | Runs | Sealed rankings per search | Original split kept | Progress kept | Extreme pair kept |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| [A](A/tables.md) | Dumas and Dickens, mixer and EMA, width 128 | 2,560 or 5,120 | 5 or 20 | 128 | 57 | 24/32 | — | 16/32 |
| [B](B/tables.md) | Darwin and CPython, width 192 | 2,560 or 5,120 | 5 or 20 | 128 | 57 | 24/32 | — | 21/32 |
| [C](C/tables.md) | Attention and depthwise convolution on the first four texts | 3,200 | 5 or 20 | 128 | 77 | 26/32 | 14/32 | 19/32 |
| [D](D/tables.md) | Cervantes and Smith, mixer and EMA, width 192 | 10,240 | 10 or 40 | 64 | 77 | 3/16 | 14/16 | 8/16 |
| [E](E/tables.md) | Two shifted grids on A's novels, ×0.60 and ×1.30 | 2,560 | 5 or 20 | 128 | 82 | 30/32 | 19/32 | 21/32 |
| [F](F/tables.md) | C's architectures with D's texts, new pairings | 8,000 | 10 or 40 | 64 | 80 | 6/16 | 13/16 | 12/16 |

The labels distinguish the original endpoint predictor of training loss plus generalization gap (`reversal_split`), the per-horizon split forecast (`traj_split`) and the progress forecast (`traj_progress`). The latter scales predicted validation change by the magnitude of recent training improvement with a floor of .08. A and B have **replayed** trajectory estimates. Only C–F had full trajectory predictions issued before continuing. All additional models share trace data within each comparison. The first study with Qwen and the 75/25 hybrid is a [separate earlier pilot](../reversal-2026-12-27/README.md). There were no new LLM calls here.

## What survived the transfer tests

The [A/B](../../scripts/portfolio.md) and [C/D](../../scripts/portfolio_transfer.md) primary was the original split model. It had to beat both early validation and the recipe rule on mean regret and remain within +.005 nats per byte on test. It passed B and C. In C a cheaper recipe retriever still achieved .00099 regret against .00297. In D the split predictor chose the lowest two rates in every comparison. The third rate won 7/8 searches at ten passes, the highest 6/8 at forty. Even a model that expects overfitting can select the wrong rates if all rates deteriorate.

We selected a rank vote and local retrieval after A/B and [locked the follow-up](../../scripts/portfolio_followup.md). The vote kept 57/64 on A/B, 22/32 on C, 4/16 on D and 32/32 on E. In [E](../../scripts/portfolio_grid.md), interpolating by log learning rate cut one-finisher regret from .01033 to .00299 overall but hurt the upper grid. A second experiment gave more completions to low-agreement searches. At 50% of training targets the vote allocation kept 30/32 on E versus 23/32 with hash allocation. It tied the control on counts in C and D. Across C–E the extreme pair beat both in mean regret (.00508 versus .01565 and .01898). Adding four snapshots of gradient norm, weight norm and minibatch loss to a [matched fit](../../scripts/portfolio_telemetry.md) increased two-finisher regret in C, D and E. See [telemetry](telemetry/).

### Final holdout

We [froze the D-selected progress method](../../scripts/portfolio_cross.md) and separately [locked a C–E challenger](selection.md) during collection of F prefixes. The eight settings had two seeds each. Regret is how far the best retained final validation loss exceeds the best of all four. Test difference subtracts test loss of the exhaustive validation winner from test loss of the chosen validation finalist. A negative value is possible. Lower is better for both, in nats per byte.

| Policy | Training targets | Kept | Regret | Test difference |
|---|---:|---:|---:|---:|
| Train lowest and highest directly | 50% | 12/16 | .00092 | −.00107 |
| Early validation | 60% | 9/16 | .05160 | +.04761 |
| Gap ratio | 60% | 12/16 | .00134 | +.00013 |
| Original split | 60% | 6/16 | .04536 | +.03448 |
| Best of three matched races, chosen afterward | 60% | 11/16 | .00809 | +.00625 |
| **Progress, primary** | 60% | **13/16** | **.00059** | +.00003 |
| Split path, secondary | 60% | 11/16 | .00304 | +.00085 |
| Progress and original split rank vote | 60% | 12/16 | .00126 | +.00022 |
| Progress then original split | 60% | 13/16 | .00199 | −.00107 |
| Progress then retrieval | 60% | 13/16 | .00199 | −.00107 |

Progress passed its specified test. The secondary method missed. Against the direct pair, progress did better on validation in four comparisons, tied ten and did worse in two. Its .000332 advantage has a descriptive 95% setting bootstrap interval of [−.00115, +.00165] using 10,000 draws and seed 6434. Its test loss was .00110 worse. All eight comparisons at forty passes retained the winner with either policy. The paper gives each miss. Progress did poorly in C and E, so D and F do not justify using it unconditionally.

With cost expressed as a fraction of exhaustive training, minimize **regret + λ × cost**. On F the direct pair beats progress when λ exceeds (.000924 − .000592)/.10 ≈ .00332 nats per byte per exhaustive search. For mean held-out loss the direct pair was cheaper and better. The result depends on the objective.

### Does the selected rate work again?

In a [post hoc replay](../../scripts/portfolio_reuse.md), we searched on the first seed, then evaluated only the chosen rate on the second seed. Joining by rate avoids the shuffled candidate labels. The baseline finishes all four on seed one and trains its validation winner again, for five full runs. Here the budgets include that second-seed deployment. Test difference uses the same second seed for both choices. Large misses exceed +.01 nats per byte.

| Search rule | Targets | Same rate as exhaustive | Large misses | Mean test difference |
|---|---:|---:|---:|---:|
| Early validation | 68% | 49/80 | 24 | +.03143 |
| Local curve retrieval | 68% | 59/80 | 10 | +.00907 |
| Lowest and highest | 60% | 48/80 | 16 | +.00251 |
| Highest + recipe retrieval | 60% | 62/80 | 6 | +.00079 |
| Highest + original split | 68% | 58/80 | 5 | +.00044 |
| **Highest + curve retrieval** | **68%** | **64/80** | **3** | **+.00002** |

Reserving the highest rate accounted for much of the apparent improvement. With that slot protected, curves beat recipe alone in nine, tied in 68 and lost in three. Five of six text averages favored curves. CPython went the other way. The largest miss against exhaustive search was +.02270 on Dickens. Inspect [all seed transfers](reuse.json) and [the additional recipe and fixed-pair controls](anchors.json). The strong combination was selected on these outcomes. Its performance needs replication. Try `high_recipe`, `high_rp_local` and `traj_progress` with the [selector](../../docs/shortlist.md). These commands never change training jobs.

### Why simulation and automatic stopping are still risky

The five-model median had .09206 mean absolute path error on 384 prospectively forecast runs. It was within 5% of actual byte perplexity at 107 endpoints and at all 16 future measurements on 79 runs. The per-series whole-path counts were 22/128 in C, 7/64 in D, 35/128 in E and 15/64 in F. Progress kept the winner in F051 while forecasting its final loss at 1.719 versus 2.611 observed. Ranking can work when absolute errors are large.

The fixed alert at risk ≥ .5 detected 61 of 137 overfitting signatures and raised 61 false alarms. Here a signature means final validation loss rose by more than .01 from the prefix while training loss fell. Of 78 early leaders that lost by more than .01, only 33 met this definition. Automatic removal would have discarded ten eventual winners and left two searches empty. See the [alert diagnostic](../../paper/alerts.tex) and [counts](../../paper/generated/transfer-alerts.tex).

## Accounting and provenance

* All 640 runs finished, with 1,478,492,160 training targets and 126,769,152 dense test targets. Prefixes plus two resumed suffixes use 60% of targets, since .20 + .80 × 2/4 = .60. Only the original split pair ran as a separately timed continuation. Prefix and selected stages took 4,275.41 s of 7,106.12 s of training stages. Issuing the rankings took 1.46 s. Dense testing took 168.52 s. All stages together took 7,276.10 s (121.27 minutes on two A100s), approximately $8.87 at the displayed $4.39 per pod-hour. This is a stage estimate. Setup, preflight, gaps, fitting, idle time and storage are extra. We paid to complete every candidate. Projected savings and replay costs are not a measured reduction in billing.
* The training environment used Python 3.12.3, PyTorch 2.8.0+cu129, CUDA 12.9, NumPy 2.5.4, driver 595.112.07 and two A100-SXM4-80GB devices. The raw logs include CUDA restoration, sibling isolation and preflight checks on both devices. Each series folder contains its own plan and source SHA256 values, fit, issue, gate, audit, trajectories and scores. [Aggregate outcomes](followup.json) preserve timing and setting-level comparisons.
* Every raw file on the pod matched the [3,482-entry transfer manifest](pod-files.sha256). The [archive manifest](../../catalog/artifact_snapshots/portfolio-2026-12-27.files.json) adds 42 corpus files and includes 1,292 full-state checkpoints. All 73 compressed parts passed a streamed download comparison and every local file passed [restore verification](../../catalog/artifact_snapshots/portfolio-2026-12-27.verified.json). See the [GitHub receipt](../../catalog/artifact_snapshots/portfolio-2026-12-27.published.json). The data release points to commit `61458d1`. Later report revisions are on main.
* All six audits and the documented replay passed. The original F scoring command lacked an import. The replay wrapper supplies that import without changing the sealed code, inputs or outputs. The final code checks passed 996 pytest cases (78 skipped, one CPU-detection warning), 232 unittest cases and 11 separate paper tests. Both protocol structure checks passed. The 16-page LaTeX preprint compiles in an isolated source bundle. It is a working draft.

## Next experiment worth funding

Freeze both highest-rate rules and compare them with the direct extremes, all six fixed pairs and budget-matched promotion schedules on larger models and independently sourced corpora. Decide on the learning rate with one seed, train it on another and score unseen test text. Charge history, exact resumes, inference and restarts. Require the advantage to survive separate reporting by corpus, a shift in the grid and a fresh cost measurement before allowing a prediction to stop a training job.

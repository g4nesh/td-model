# Forecasting longer training from the first 20%

**The frozen adaptive predictor forecast the average curve better than a power law, but failed to keep the eventual winner in any of four shortlists.** Its main mistake was predicting more remaining improvement for flat learning rates. Cosine decay actually finished ahead in all 12 matched comparisons.

[Interactive replay](replay.html) · [Protocol](protocol.md) · [All metrics](metrics.json) · [Verification](audit.json) · [Prior research](../../docs/simulation-research.md) · [Private archive](https://github.com/g4nesh/td-model/releases/tag/sim-transfer-2026-12-27)

## What was tested

We trained 24 new WikiText-2 byte language models on two A100-SXM4-80GB GPUs. These are small models, with about 2.5 times as many parameters as the previous 1.89M-parameter models. Two architectures new to the fits crossed two budgets and three peak learning rates with flat and cosine schedules. All 24 runs actually finished, including the candidates every policy would have dropped.

| Panel | Parameters | Steps | First 20% | Actual best | Best final loss |
|---|---:|---:|---:|---|---:|
| A · Gated CNN | 4,675,840 | 6,400 | 1,280 | A4 · 0.001109 cosine | 1.50869 |
| B · Gated CNN | 4,675,840 | 12,800 | 2,560 | B2 · 0.000433 cosine | 1.45268 |
| C · Rotary decoder | 4,757,120 | 6,400 | 1,280 | C4 · 0.001109 cosine | 1.43683 |
| D · Rotary decoder | 4,757,120 | 12,800 | 2,560 | D4 · 0.001109 cosine | 1.36487 |

Each method issued 16 validation-loss predictions for 25% through 100% together. Inputs contained five measurements ending at 20%. Only the PCA control also consumed four internal-state snapshots. The language model received candidates together in each panel, so it could compare visible prefixes. Each panel used a different seed, shared across its six candidates. These are **four ranking tasks with one seed per panel**. A narrow win like the 0.00048 gap between B2 and B4 may change with another seed. The validation measurement covers four fixed batches of 512 byte targets. No independent test metric was optimized or scored.

## Frozen comparisons

Mean absolute errors are in nats per byte. Lower is better. The trajectory score equally weights the 16 future points and then the runs. A perplexity hit requires absolute relative error at most 5%. Winner retention counts the panels where one of two shortlisted candidates finished best. The shortlist is chosen from predicted endpoints.

| Method | Trajectory MAE | Final MAE | Final PPL hits | All 16 PPL hits | Winner kept |
|---|---:|---:|---:|---:|---:|
| Frozen adaptive | **0.0435** | 0.0745 | 11/24 | 10/24 | **0/4** |
| Prefix power law | 0.0556 | 0.0880 | 8/24 | 7/24 | 3/4 |
| Remaining-gain ridge | 0.1151 | 0.1274 | 5/24 | 1/24 | 0/4 |
| Ridge without intermediate speed | 0.0507 | 0.0665 | 10/24 | 6/24 | 0/4 |
| Historical neighbors | 0.0710 | 0.0865 | 5/24 | 0/24 | 2/4 |
| Reference with decaying offset | 0.1345 | 0.1941 | 2/24 | 0/24 | 0/4 |
| Hold current loss | 0.1698 | 0.2522 | 0/24 | 0/24 | 2/4 |
| Original frozen 20% | 0.8283 | 0.6300 | 0/24 | 0/24 | 0/4 |
| Original PCA | 1.9378 | 0.1058 | 6/24 | 0/24 | 0/4 |
| Qwen3-14B on all prefixes | 0.3398 | 0.3038 | 4/24 | 0/24 | 2/4 |
| Qwen3-14B with estimates | 0.2102 | 0.1966 | 4/24 | 0/24 | 0/4 |

The adaptive method reduced pooled trajectory error **21.8%** versus the power law. The gain was concentrated in the long CNN panel (0.0564 vs 0.1177). Each method won two panels. Adaptive kept 265/384 individual predictions within 5% perplexity. A whole run met that bar only 10/24 times. The pointwise observations within a run are correlated.

### Why forecast accuracy and search diverged

* **Every adaptive forecast hit its maximum forward shift.** Even after advancing the 1,600-step GRU reference by 15 percentage points, the method had no further room to align a faster prefix. This is evidence of extrapolation pressure. It does not prove that raising the cap again would help.
* **The schedule effect reversed.** Adaptive expected a further 0.3291 loss reduction on flat schedules and 0.2778 on cosine. The actual gains were 0.2142 and 0.2902. The estimated flat advantage was 0.0513, while cosine won by 0.0760 on average. Adaptive chose exactly the two best flat prefixes in every panel. All winners used cosine.
* **Learning speed needs a model of how it changes.** Using explicit speed features in the new ridge more than doubled trajectory error versus its matched control. The full model overestimated remaining gains by 0.1274 on average. Both models were fit on the same 112 shorter histories. Their comparison tests one encoding of speed with only two historical durations. A different speed model below did better.
* **Endpoint error can hide a broken path.** PCA projected losses as high as 6.81 despite its relatively modest endpoint error. Keep the full trajectory score alongside endpoint accuracy.

## Did screening help the language model?

Automatic approval review blocked transmission of private experiment prefixes to an external GPT service. Only synthetic interface checks ran with that client. All scored language-model forecasts came from [Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B/tree/40c069824f4251a91eefaf281ebe4c544efd3e18), run locally on the pod with verified weights. Results apply to the tested prompts, constrained digits, greedy BF16 decoding and two shuffled candidate orders. This leaves frontier GPT performance open.

| Inputs | Candidates per order | Total tokens across both orders | Trajectory MAE on the same eight | Final MAE on the same eight |
|---|---:|---:|---:|---:|
| Full pool, raw | 24 | 13,752 | 0.3433 | 0.3112 |
| Screened, raw | 8 | 6,304 | 0.7415 | 0.2798 |
| Full pool, assisted | 24 | 20,104 | 0.2216 | 0.2179 |
| Screened, assisted | 8 | 8,772 | 0.1228 | 0.1720 |
| Adaptive alone | — | — | 0.0445 | 0.0747 |

The screen reduced the number of candidates by two thirds. Input plus output tokens fell **54.2% raw** and **56.4% assisted**. Padded batches and fixed output grammar mean these are token counts. They do not establish wall-time savings. Assistance improved Qwen’s mean forecast, but raw all-candidate trajectory MAE ranged from 0.124 to 0.561 between orders. On A1 one order predicted 5.781 at the first future point after a measured cutoff near 1.79. The model sometimes restarted the curve. Assisted answers could repeat estimates. Format compliance alone does not protect against either failure.

The ensemble screen kept exactly the same unordered pairs as current loss. It retained 2/4 winners and averaged 0.00925 loss regret after completing both survivors. Expected random two-of-six selection gives 1/3 retention per panel and 0.02520 regret. Qwen could only reorder the screened pair. Its top-one regret was 0.0443 raw or 0.0713 assisted, compared with 0.00925 for simply picking the current-loss leader. There is no demonstrated LLM advantage here.

A [step-matched staged replay](clock.md) kept three current leaders at 20% and one at 60%. It recovered 3/4 winners with 0.00412 mean regret, matching the power-law shortlist. Both would use 107,520 of 230,400 updates if used live and if resumption were free. **Actual training used all 230,400 updates.** The replay excludes the cost of collecting history, forecasting, measurement and interruptions.

## Exploratory and post-hoc findings

The [progress-clock experiment](clock.md) was designed after inspecting the locked forecasts but before accessing suffix outcomes. The square-root LR clock designated for this exploration scored 0.0419 trajectory MAE. The speed-only control scored 0.0402. Among these variants the cumulative LR area scored best at 0.0382, with 0.0655 final MAE. Restricting current-loss ranking to cosine candidates kept 4/4 winners, as did several pre-existing effective-rate variants. The fixed pool favors cosine, so an apparent ranking success can arise from schedule preference alone.

After reading the outcomes, I tested two ideas in a [separate replay](recalibration.json).

| Post-hoc method | Trajectory MAE | Final MAE | All 16 PPL hits | Winner kept |
|---|---:|---:|---:|---:|
| Equal blend of adaptive and LR-area speed | **0.0222** | **0.0389** | 16/24 | 1/4 |
| Schedule-specific adaptive correction from the other architecture | 0.0381 | 0.0603 | 5/24 | 4/4 |
| Current loss plus mean remaining change by schedule from the other architecture | 0.0378 | 0.0592 | 5/24 | 4/4 |

The blend paired errors of opposite sign and improved average trajectory MAE in each panel. The schedule correction fixed ranking, but the schedule mean control did just as well or better on mean errors. These methods were chosen after inspecting the cohort. Even with whole-architecture separation during fitting, the design decision used the outcomes. **Use them as candidates for the next test.**

## Next experiment

1. Freeze the 50/50 blend for numerical forecasting. Test whether it improves both trajectory and endpoint MAE against adaptive, prefix power and speed alone across new seeds, a different corpus and longer budgets. Require paired results by architecture and schedule.
2. Treat selection separately. Compare the schedule mean, latest loss, always-cosine, power-law and staged controls on a pool that also includes delayed decay and multiple warmup lengths. Include repeated seeds and independently vary scale and duration. Continue an audit sample of rejected runs.
3. Give a language model a proposal role. Generate typed configurations from a shared default and bounded search space, score them with the frozen numerical model, and compare with random and Bayesian proposals using the same scheduler and total cost. Compare probability forecasts against [FT-PFN](https://proceedings.mlr.press/v235/rakotoarison24a.html) and test whether uncertainty keeps additional winners. See the [research review](../../docs/simulation-research.md).

## Reproduce

Run from the repository root. The [input](example-prefix.json) is run C4. Supply five validation NLLs at 0%, 5%, 10%, 15% and 20%, plus total steps, peak LR and schedule. The [example output](example-forecast.json) includes forecasted perplexity and remaining gain. It needs no GPU, private API or restored checkpoint.

```sh
D=reports/sim-transfer-2026-12-27
.venv/bin/python -m scripts.simulate_prefix "$D/example-prefix.json"
```

The full audit requires the earlier hybrid snapshot and this study's raw snapshot. Use a scratch report directory because the scoring tools refuse to overwrite results.

```sh
R=runs/sim-transfer-2026-12-27
D=reports/sim-transfer-2026-12-27
OUT=$(mktemp -d)
cp "$D"/{plan,gain,issued,qwen,gate,clock,weights}.json "$D/pod-files.sha256" "$OUT/"
.venv/bin/python -m scripts.simulation_results "$R" "$OUT"
.venv/bin/python -m scripts.simulation_recalibrate "$OUT"
.venv/bin/python -m scripts.simulation_replay "$OUT" --followups
```

### Audit trail

* The [plan](plan.json) was committed in a0598e9. The fit and prompts were committed in 5fb8e95. The [forecast gate](gate.json), [numeric forecasts](issued.json) and [Qwen answers](qwen.json) were committed in 1e506b9 before starting final continuations. The [clock forecasts](clock.json) were committed separately in db4df04. The scoring code was committed in 26dd37b.
* Both A100s passed 21 architecture tests each. Full-size profile checks reproduced snapshots exactly through an intervening sibling. All 12 warmup pairs matched on recorded loss, optimizer summaries and telemetry. All 217 pod files matched the [pod manifest](pod-files.sha256). The experiment archive adds three locally generated records for 220 files, including 52 complete training checkpoints. The reusable public Qwen weights are referenced by [revision and hashes](weights.json).
* Python 3.12.3, PyTorch 2.8.0+cu129, CUDA 12.9. The prefix span was 267.5 seconds, continuation span 1,040.2 seconds, total first-to-last elapsed time 1,659.4 seconds including intervening setup, language-model inference and sealing. Qwen generation and loading took up to 82.1 seconds per order in parallel. These times exclude earlier setup, historical donor collection and later archival.
* All 28 archive parts were downloaded into a fresh cache and [verified](../../catalog/artifact_snapshots/sim-transfer-2026-12-27.verified.json) against the local 220 files. The [audit](audit.json) reproduced all 96 prior adaptive predictions, refit the historical gain model, replayed forecasts, verified both forecast hashes and checked that suffix starts followed the gate. It parsed the 32 saved Qwen responses without regenerating them. No failed or excluded target attempts. This is a small validation-curve pilot. It provides no weight simulation, KL forecasts or guarantee for other datasets.

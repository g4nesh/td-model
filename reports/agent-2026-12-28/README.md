# Can a training forecast improve Qwen’s experimental search?

**28 December 2026 · Matched-budget pilot** · [Three-page paper](../../paper/main.pdf) · [Interactive comparison](explorer.html) · [All strategies at a glance](comparison-600.svg) · [Per-work results](decisions.csv) · [Frozen plan](../../docs/agent-search.md)

**Keep the fixed grid as the default for this search space.** It needed zero model calls, cost the least and finished within 0.0015 nats/byte of the best observed strategy. If Qwen already proposes experiments, finishing all four proposals was the strongest model-only option. The clearest use for an early forecast is to protect slower learners when the same small training set is reused many times.

The preselected predictor **failed** the [proposal’s decision rule](../../paper/proposal.tex). The lowest mean came from a different, exploratory rule that predicts training loss and the generalization gap separately. Its lead over finishing every Qwen proposal was small enough to reverse when leaving out one book.

## What we ran

An open-weight [Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B/tree/9216db5781bf21249d130ec9da846c4624c16137) chose peak AdamW learning rates for a **1,825,280-parameter** causal byte model. The 32B model served as the experiment planner. We trained the smaller models from scratch. This tests a constrained part of research automation. It says little about an agent writing code, an unconstrained reasoning model or a 32B training run.

* **Eight new works in six languages.** Each work had a common search seed across rates, a different shared seed for final fits, and disjoint ordered train, validation and test ranges. We used 60k–800k training bytes per work. The [overlap audit](../../catalog/agent-text-20261228/sources.json) found seven repeated spans of at least 128 bytes across full splits. All training-side matches were beyond the training prefixes used here. Shorter repetitions and Qwen's pretraining exposure remain possible.
* **Same starting point.** For each work Qwen proposed four of 24 possible rates. Each agent strategy started with these four. After each round Qwen saw its own funded observations and remaining budget. Later proposals could diverge. Decoding was greedy, non-thinking and constrained to menu letters. For Qwen ranking we rotated the four options four ways. The median initial probability mass on allowed ranking letters was 0.277, so this prompt and decoder matter.
* **Same training allowance.** Per work, each strategy used exactly 12 full schedules of training targets for search plus one final training run, or 42,598,400 byte targets. One schedule was 6,400 updates × 512 targets with context 64 and width 320. Every strategy also had a limit of 600 single-A100 seconds plus 75 seconds reserved for the final fit and test. Each finished under both caps. The longest final fit including test took 43.13 seconds.
* **Real queries, shared training runs.** We ran all 192 work–rate combinations to completion once for auditing. Each policy saw only the part of a curve it purchased. For example, a 20% screen buys four prefixes and two continuations per round, allowing five rounds and ten completions. Finishing every proposal allows three rounds and twelve completions. We locked the lowest completed validation-loss choice in each search before testing. We retrained all 45 distinct work–rate choices across budgets on fresh seeds, sharing the same observed outcome for identical choices. No test outcomes entered search.
* **What equal budget means.** Both limits were identical, and training targets matched exactly in the main comparison. Actual spend varied. Costs replay measured training, evaluation, initialization, proposal, ranking and numerical selection times with profiled pause and restore overhead. Each strategy pays for identical calls in full. This estimates a warm system with two occupied A100s at $4.39 per pod-hour, or **USD = (search seconds + final seconds) × 4.39 / 7,200** for one GPU. We did not run 21 separately billed live searches. Token counts measure Qwen input and output, separate from byte targets. Shared weights, setup, existing predictor history and extra audit runs are outside the policy cost.

## What changed the result

**Selection alone.** The preselected rule keeps the highest proposed rate and fills the second slot by matching the early curve and recipe against previous runs. With the same starting proposals it kept the eventual validation winner on 8/8 works, versus 6/8 for Qwen ranking and 6/8 for the plan-only rule. That advantage did not carry through the adaptive search. The plan-only rule uses the largest rate and historical recipe information, skipping prefix training. It can ask for six sets of proposals instead of five.

**The primary test.** To advance, the preselected rule had to beat both controls on mean final loss, win on at least six works against each, and never trail either by more than 0.01. It beat both on only one work. Against Qwen ranking it won three, tied four and lost one, with mean difference −0.093324 and paired 95% interval [−0.248332, +0.001687]. It lost 0.011152 on *Ulysses*. Against the plan-only rule it went 1/6/1, averaging +0.000145 [−0.004766, +0.005201]. It lost 0.013869 on *The Federalist Papers*.

**The exploratory lead.** Split reversal ranks proposals by predicted final training loss plus predicted final validation-minus-training gap. It used 79.3% fewer Qwen tokens and cost 1.0% less than Qwen ranking. Against Qwen finishing every proposal, it used **95.4% more** Qwen tokens and cost **0.8% more**. It won three, tied four and lost one with mean difference −0.003293 [−0.012301, +0.004234]. Against the fixed grid it went 3/3/2 with difference −0.001494 [−0.007107, +0.004498]. Seven of eight outcomes matched the plan-only rule. Its sole improvement there was on *Os Maias*. The 75/25 combinations paid for Qwen ranking in addition to numerical forecasts. Neither improved the mean over Qwen finishing all four.

### Early progress sometimes reverses

On *Dream of the Red Chamber*, Qwen proposed both 0.00062 and 0.00032 in round three. At 20%, validation favored 0.00062 by 0.119 nats/byte. Qwen discarded the slower rate. The audit showed that training loss at 0.00062 kept falling from 2.200 to 0.877 while validation loss rose from 2.362 to 2.798. At 0.00032, validation improved from 2.481 to 2.152. Split reversal kept the slower rate in its own search. On the fresh seed, the two rates scored 2.727 and 2.112 test loss, respectively. Plan-only also found that rate.

The two 60k-byte works account for nearly the whole gap versus Qwen ranking. Excluding them as a **post hoc diagnostic**, the mean losses on the remaining six were 1.51919 for Qwen finishing all four, 1.52107 for both split and plan-only, and 1.52300 for Qwen ranking. Reuse is confounded with language and work. We need a within-work comparison to tell whether reuse causes the change.

### Fresh-seed test loss by work

Lower is better. Rank uses Qwen's own 20% screen. Plan, primary and split use Qwen proposals with the three selectors described above. Grid needs no Qwen calls.

| Work | Rank | Finish all | Plan | Primary | Split | Grid |
|:--|--:|--:|--:|--:|--:|--:|
| Grant’s memoirs | 1.55425 | 1.55425 | 1.55425 | 1.55425 | 1.55425 | 1.55425 |
| Ulysses | 1.98377 | 1.98001 | 1.99492 | 1.99492 | 1.99492 | 1.98001 |
| Germinal | 1.38045 | 1.38045 | 1.38045 | 1.38045 | 1.38045 | 1.39044 |
| Dream of the Red Chamber | 2.72676 | 2.11955 | 2.11231 | 2.11231 | 2.11231 | 2.11955 |
| I promessi sposi | 1.49180 | 1.49180 | 1.49180 | 1.49180 | 1.49180 | 1.49180 |
| Critique of Pure Reason | 1.44611 | 1.43730 | 1.43730 | 1.43730 | 1.43730 | 1.43306 |
| The Federalist Papers | 1.28160 | 1.27135 | 1.26773 | 1.28160 | 1.26773 | 1.28160 |
| Os Maias | 2.12679 | 2.00502 | 2.00502 | 1.99231 | 1.97463 | 1.97463 |

### All 21 policies under the main budget

The star marks the preselected rule. Test is the equally weighted mean in nats/byte. Differences and wins/ties/losses compare to Qwen ranking. Time is the average search time per work, excluding the final fit. USD and model tokens are **totals across eight works**, with final training and testing included in USD. Counts give ¹ completed search candidates, ² works retaining the first set’s best full validation result, and ³ works finding the best validation rate across all 24. A search validation winner can lose on a new seed. Qwen ranking and early validation selected the same final rates despite differences along the way.

| Strategy | Test ↓ | Δ vs rank | W/T/L | Avg. search s | Total USD | Input tokens | Output | Full runs¹ | First best² | Best of 24³ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Split reversal | 1.651673 | -0.097268 | 4/3/1 | 463.91 | 2.4619 | 27,486 | 280 | 80 | 6 | 7 |
| Fixed grid · no agent | 1.653167 | -0.095774 | 4/3/1 | 458.92 | 2.4373 | 0 | 0 | 96 | — | 2 |
| Local curves | 1.654508 | -0.094433 | 2/5/1 | 463.35 | 2.4586 | 27,488 | 280 | 80 | 7 | 5 |
| Lowest + highest rate | 1.654840 | -0.094101 | 5/2/1 | 461.27 | 2.4485 | 30,480 | 336 | 96 | 6 | 6 |
| Qwen · finish all four | 1.654966 | -0.093975 | 5/3/0 | 460.25 | 2.4429 | 14,039 | 168 | 96 | 8 | 4 |
| Gap ratio + Qwen · 75/25 | 1.654985 | -0.093957 | 3/4/1 | 468.64 | 2.4842 | 133,553 | 440 | 80 | 5 | 7 |
| Plan only + highest rate | 1.655472 | -0.093469 | 4/3/1 | 461.63 | 2.4503 | 30,490 | 336 | 96 | 6 | 7 |
| Local match + highest rate ★ | 1.655617 | -0.093324 | 3/4/1 | 463.80 | 2.4600 | 27,459 | 280 | 80 | 8 | 7 |
| Paired regression | 1.656059 | -0.092882 | 5/1/2 | 462.51 | 2.4540 | 27,467 | 280 | 80 | 4 | 5 |
| Local match | 1.656718 | -0.092223 | 2/5/1 | 463.28 | 2.4574 | 27,472 | 280 | 80 | 8 | 6 |
| Rank vote | 1.656965 | -0.091977 | 5/1/2 | 463.98 | 2.4612 | 27,475 | 280 | 80 | 5 | 4 |
| Curve blend | 1.657624 | -0.091318 | 2/5/1 | 463.79 | 2.4599 | 27,476 | 280 | 80 | 6 | 5 |
| Progress + Qwen · 75/25 | 1.658511 | -0.090430 | 5/1/2 | 468.23 | 2.4810 | 133,701 | 440 | 80 | 4 | 4 |
| Local match · hedge | 1.659212 | -0.089729 | 2/5/1 | 463.14 | 2.4571 | 27,480 | 280 | 80 | 8 | 4 |
| Gap ratio | 1.659905 | -0.089036 | 2/4/2 | 463.37 | 2.4577 | 27,492 | 280 | 80 | 5 | 5 |
| Training progress | 1.662512 | -0.086429 | 4/1/3 | 461.91 | 2.4518 | 27,496 | 280 | 80 | 3 | 6 |
| Local rank + Qwen · 50/50 | 1.673287 | -0.075655 | 2/6/0 | 468.15 | 2.4816 | 133,457 | 440 | 80 | 6 | 3 |
| Qwen · first two proposals | 1.683004 | -0.065937 | 4/1/3 | 459.92 | 2.4433 | 30,466 | 336 | 96 | 4 | 4 |
| Successive halving | 1.739497 | -0.009444 | 1/4/3 | 465.12 | 2.4654 | 27,447 | 280 | 80 | 3 | 2 |
| Early validation | 1.748941 | +0.000000 | 0/8/0 | 464.43 | 2.4634 | 27,479 | 280 | 80 | 6 | 3 |
| Qwen · rank at 20% | 1.748941 | +0.000000 | 0/8/0 | 469.30 | 2.4871 | 133,408 | 440 | 80 | 6 | 3 |

Intervals use 20,000 paired resamples of the eight works with seed 281201. There is only one search and one deployment seed per work. The 237 fits, 742 unique model calls and 21 strategies do not increase that sample size. Intervals are descriptive and unadjusted for exploring alternatives. [Summary and paired estimates](summary.json) · [Round ledger](rounds.csv) · [All audit curves](curves.json)

## Budget sensitivity and next decision

The smaller caps truncate the same 600-second histories at whole-round boundaries. Qwen was told the main budget. These comparisons have different training totals and cannot establish prospective savings.

| Search cap | Strategy | Mean test | Eight-work USD | Qwen tokens | Training targets incl. final |
|---|---|---:|---:|---:|---:|
| [300 s](comparison-300.svg) | Grid | 1.662033 | 1.0337 | 0 | 144,179,200 |
| 300 s | Lowest + highest | 1.654477 | 1.3242 | 13,170 | 183,500,800 |
| 300 s | Preselected | 1.654061 | 1.5570 | 14,159 | 214,958,080 |
| [450 s](comparison-450.svg) | Grid | 1.666757 | 1.7801 | 0 | 249,036,800 |
| 450 s | Finish all | 1.654334 | 1.7859 | 9,330 | 249,036,800 |
| 450 s | Split reversal | 1.651673 | 2.0095 | 20,549 | 277,872,640 |

Split had already reached its 600-second mean by the 450-second cutoff. The next useful test is to freeze split and a simple low-rate safeguard before running new searches. Vary training bytes **within** each work, use multiple seeds, and give each agent the actual shorter cap. Include grid, plan-only and finish-all again. Measure how often the safeguard rescues a discarded winner, how often it displaces one and whether it reduces final loss per dollar.

## Compute, provenance and reproduction

* Two NVIDIA A100-SXM4-80GB GPUs, one BF16 Qwen replica each. PyTorch 2.8.0+cu129 and Transformers 4.57.3. [Pinned weights and hashes](weights.json). We checked all 17 model shards against the pinned revision. The public weights can be downloaded again. No proprietary API was used.
* 192 search and 45 final runs used 776,601,600 training targets. There were 354 unique proposal and 388 unique ranking calls totaling 522,002 input and 2,866 output tokens. Times summed across workers were 7,335.17 seconds of search training, 266.08 of Qwen calls and 1,823.94 of final runs. The elapsed interval from first training to last deployment was 4,893.93 seconds, about **$5.97** at the quoted pod rate. This interval includes the audit. It excludes pre-run setup, export and other time outside the interval and is not a provider invoice. Do not sum the 21 replay costs. Separate recorded timings include weight download 274.72 s, verification 96.34 s, load 44.48 s, warmup 1.61 s and profiles 22.28 s. Some stages overlapped.
* Training plan at `10b1127`, runtime at `706022d`. [Training lock](freeze.json) · [Inference lock](inference-lock.json) · [Choices before test](choices.json). An initial CUDA setup check on each device lacked the smoke config. After supplying it both passed 72 tests and seven subtests each, including unchanged restoration and sibling isolation. No failed study jobs or excluded books. An initial export hit a path ordering mismatch. The [supervisor and error log](transport.log) preserves the failed attempt. Fix `df17d10` allowed all 1,844 files to be verified without retraining.
* [Private snapshot](https://github.com/g4nesh/td-model/releases/tag/agent-2026-12-28) · [Manifest](../../catalog/artifact_snapshots/agent-2026-12-28.json) · [Verification](../../catalog/artifact_snapshots/agent-2026-12-28.verified.json). The receipt covers data, checkpoints, telemetry, model calls and test results. All 19 archive parts and two manifests matched after downloading from GitHub. A second local replay reproduced all 12 generated files byte for byte. Local checks passed with 1,054 pytest passes, 88 skips and one CPU-count warning. The unittest run reported 265 tests and ten skips. Protocol validation covered the design template only. Use an authenticated GitHub CLI and a project environment with sync dependencies. Skip the restore command if the full study is already present.

```sh
.venv/bin/python scripts/local_handoff.py --tag agent-2026-12-28 --skip-install
out=$(mktemp -d)
.venv/bin/python -m scripts.agent_results runs/agent-2026-12-28 "$out"
.venv/bin/python -m scripts.agent_figure "$out"
.venv/bin/python -m scripts.agent_explorer "$out"
for f in "$out"/*; do cmp "$f" "reports/agent-2026-12-28/${f##*/}" || exit 1; done
```

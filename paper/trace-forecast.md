# Can a training dynamics model help an LLM choose better training recipes?

Ganesh Talluri

We want to give an AI research agent a way to learn from past experiments. The agent proposes an optimizer, a learning rate and a schedule. A smaller model trained on past runs uses the first 20% of the new run to predict its final validation loss. The agent can use that forecast to decide what to change.

**Can the same LLM design a better recipe with that help than it can on its own?** So far, we’ve seen the clearest benefit when the predictor helps narrow down a list of options. We still need to test whether it helps the LLM invent better options in the first place.

## One decision the forecast changed

In [trial G021 on War and Peace](../reports/gap-match-2026-12-27/issued.json), two of the four recipes used the same peak learning rate. One held it steady after warmup. The other gradually lowered it on a cosine schedule. At step 960 of 4,800, the steady rate had a slight lead. Qwen3-14B chose it.

| Schedule | Loss at 20% | Predicted final loss | Actual final loss |
| --- | ---: | ---: | ---: |
| Steady | 2.193 | 1.813 | 1.570 |
| Cosine | 2.198 | 1.767 | 1.536 |

With the forecasts, [Qwen switched to cosine](../reports/gap-match-2026-12-27/gate.json). The predictor missed both final losses by more than 0.2, yet it got the order right. Validation loss measures how well the model predicts unseen text. We report loss in nats per byte. Lower is better.

## Did the forecasts help across runs?

Our [first predictor](../tdmodel/gap_forecast.py) learned from 24 runs. It took the median of five forecasts based on how much training loss would fall and how far validation loss would drift from it.

We [asked Qwen to pick one of four recipes](../scripts/gap_qwen.py) with and without those forecasts. Both versions saw the same early training and validation curves and had equal training and token budgets. We rotated the options to reduce position bias. We finished every run to check what Qwen missed.

- [Two rates and two schedules](../reports/gap-match-2026-12-27/README.md) gave us 32 decisions on War and Peace and Les Misérables. Forecasts raised Qwen’s correct picks from **26 to 31**. Mean final validation loss fell from 1.4773 to 1.4659. Always taking the higher rate with cosine did just as well.
- [Four rates with heavier data reuse](../reports/gap-reuse-2026-12-27/README.md) gave us 16 more decisions on the same two books. Winners rose from **3 to 7**. Loss fell from 1.9294 to 1.9190. The predictor alone did better at 1.9000.

Mean absolute forecast error was 0.107 in the first study and 0.177 in the second. Both comparisons were exploratory. Both 95% intervals for the change in loss with advice included zero. The predictor alone matched or beat the combination in both settings.

## What did the model learn from 192 training traces?

Each run gave us a trace showing how training and validation loss changed over time. We trained a new predictor on all 192 traces. Given a recipe and the first 20% of its trace, the model learned to predict what would happen at the final step.

A model can keep improving on familiar text while learning little about new text. To account for that, we [fit two regressions](../tdmodel/reversal.py). One predicted final training loss. The other predicted the final gap between validation and training loss. We added them to predict final validation loss.

We froze the model and tested it on [128 runs on Moby Dick and Middlemarch](../reports/reversal-2026-12-27/README.md) using the same two small language model architectures. Its [mean absolute error](../reports/reversal-2026-12-27/tables.md) was **0.078**, versus **0.180** for a model given the recipe alone. We chose this version for follow-up after comparing several variants.

Better forecasts didn’t always lead to better picks. The trace model picked the winner in 14 of 32 groups, compared with 16 for the recipe-only model. But its top two included the winner in **31 groups versus 27**. That made shortlisting worth testing.

## What if Qwen proposes and the predictor ranks?

On [six new books](../reports/retrieval-2026-12-29/README.md), Qwen3-32B proposed four learning rates at a time from a list of 24. After 20% of training, either Qwen or the predictor picked two runs to finish. Qwen saw the results before proposing the next four. We also tried averaging the predictor’s rankings with those from a second model that looked up similar past runs.

We replayed each search with a training budget equivalent to 12 full runs. We retrained each selected recipe from scratch with a new random seed and scored it on held-out test text.

| Search method | Mean test loss | LLM tokens per search |
| --- | ---: | ---: |
| Qwen proposes and ranks | 1.87540 | 16,689 |
| Qwen proposes, forecast ranks | 1.80537 | 3,465 |
| Qwen proposes, both predictors rank | 1.80362 | 3,465 |
| Fixed grid of 12 rates | 1.80387 | 0 |

The combined ranking beat Qwen’s ranking on all six book averages. It used 79% fewer LLM tokens but cut estimated cost by only 3.6%. A cheaper fixed grid came within 0.0003 of its test loss.

In a [separate search over 32 recipes](../reports/scale-2026-12-29/README.md) that also varied optimizer, batch size and weight decay, Qwen choosing directly beat the combined ranking on both books. The ranker had no explicit inputs for optimizer or batch size.

## The missing test

We would let the same LLM design and revise recipes on new datasets and architectures. Both agents would see early curves. Only one would see the frozen forecasts. We would match total budgets including training, forecasting and LLM calls, then compare test loss across fresh seeds. The predictor alone and a fixed grid would serve as controls.

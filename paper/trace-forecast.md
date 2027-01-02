# Can past experiments help an AI agent design a better training recipe?

Ganesh Talluri

## Abstract

We test whether forecasts learned from past runs help an AI agent design training recipes. On 12 books, Qwen wrote better first drafts on average without forecasts. Advice improved revisions on short, heavily repeated extracts and hurt on longer ones. Using only training settings to generate advice led to the same revision in 23 of 24 cases.

## 1   Introduction

We want to give an AI research agent a way to learn from past training run traces. Say we have an experiment where the agent has started four training runs and has enough time to finish one. It can see which run is ahead. Can it tell when a slower start is worth waiting for?

We wanted to see if we could design better training recipes natively with Qwen3-14B, a language model acting as our research agent. We started by asking it to [choose among four recipes](../reports/gap-match-2026-12-27/plan.json). We were training a smaller model on *War and Peace*. Two runs differed only in how we adjusted the learning rate, which controls how big a change the model makes each time it learns from a batch of examples.

After a short warmup, one recipe had kept the rate steady and the other gradually lowered it. At step 960 of 4,800, the steady rate had a slight lead on passages the model hadn’t trained on. Qwen chose the steady rate.

We asked again, adding a forecast of how each run would actually finish. [Qwen switched](../reports/gap-match-2026-12-27/gate.json) to the recipe that lowered the rate. By the end of training, that run was doing better on new passages. Both runs improved more than the forecast suggested. What made it useful was that it anticipated which one would pull ahead.

![Training and validation loss for the steady and cosine schedules. Cosine finishes with lower loss on both.](generated/trace-reversal.png)

**Figure 1.** [Two runs on War and Peace](../reports/gap-match-2026-12-27/trajectories.json) at the same peak rate. As [forecast at step 960](../reports/gap-match-2026-12-27/issued.json), cosine decay finished with lower validation loss (1.536 vs. 1.570 nats per byte). Insets show the last 20% of training.

A training trace records prediction errors on familiar text and on new passages. We call the error on new passages validation loss. Our [first predictor](../tdmodel/gap_forecast.py) learned from 24 runs to forecast final validation loss from the first 20% of training. Across [32 decisions](../reports/gap-match-2026-12-27/README.md), always choosing the higher rate with cosine decay matched Qwen with forecasts. Could the forecasts help Qwen design its own recipes?

## 2   Testing recipe design

We trained a [new predictor](../reports/recipe-2027-01-01/frozen.json) on 1,536 traces from 40 books and froze it. For a run in progress, it predicts the change in validation loss after the first 20%. For a recipe nobody has tried, it starts with an estimate based on the settings and adjusts it according to how similar runs are doing.

We tested on [12 new books](../catalog/recipe-20270101/sources.json), eight with an 11-million-parameter Transformer and four with a 40-million-parameter Transformer. For each book we used a short extract, then extended it to six times its length for a separate run. Over 1,600 steps the model saw the equivalent of 25 passes over the short extract or about four over the longer one.

Qwen3-32B saw the first 20% of four runs. We asked it to write a recipe, try three of 16 recipes in sequence, or revise the learning rate in its own unaided draft. A recipe specifies an optimizer, learning rate, schedule and weight decay. Draft advice covered the four runs already underway. For the other tasks, we added estimates for untried recipes. We matched training budgets and token limits within tasks. We trained each distinct recommendation twice from scratch and scored it on separate test passages.

**Table 1.** Mean test loss in nats per byte. Lower is better. We subtract Qwen’s unaided loss within each task and bootstrap 95% intervals over books, averaging both lengths and seeds per book.

| Task | Qwen alone | With forecasts | Change [95% interval] |
| --- | ---: | ---: | ---: |
| Write a recipe | **1.7173** | 1.8586 | +0.1413 [−0.0158, +0.3122] |
| Try three recipes | **1.6209** | 1.8027 | +0.1818 [+0.0617, +0.3226] |
| Revise the draft | 2.0053 | **1.7154** | −0.2899 [−0.4012, −0.1926] |

## 3   When did advice help?

![Validation loss for the original draft and Qwen revisions with and without forecasts. Assisted revision beats unaided revision on short extracts and trails on longer extracts.](generated/trace-revision.png)

**Figure 2.** [Validation loss during retraining](../reports/recipe-2027-01-01/revision-validation.csv) for the original draft, Qwen’s unaided revision and its revision with forecasts. Shading shows one standard error above and below the mean across 12 books, after averaging two starts per book. Insets show the final 320 steps. Table 1 uses separate test passages.

Qwen did better on average without forecasts when writing a recipe or trying three alternatives. When revising a draft, advice helped on [all 12 short extracts](../reports/recipe-2027-01-01/stability.csv) and hurt on all 12 longer ones. The gains outweighed the losses, but keeping the draft unchanged scored 1.7173, almost identical to assisted revision at 1.7154.

To isolate what the traces added, we gave Qwen forecasts based only on the settings and the amount of text available. Qwen still saw the early curves. It wrote the same recipe in [23 of 24 cases](../reports/recipe-2027-01-01/extra_paired.csv). The simpler forecast did better in the remaining case. The traces helped us [anticipate how a run would finish](../reports/recipe-2027-01-01/diagnosis.json). We have yet to show that they improve the next recipe beyond what the settings alone tell us.

**Limitations.** Draft and revision tests were [exploratory](../reports/recipe-2027-01-01/README.md). Our parser rejected the formatting of all 120 drafts. We removed that formatting and kept every recipe unchanged. Longer extracts change content as well as repetition.

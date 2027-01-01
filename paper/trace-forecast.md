# Can past experiments help an AI agent design a better training recipe?

Ganesh Talluri

We want to give an AI research agent a way to learn from past experiments. Say the agent has started four training runs and has enough time to finish one. It can see which run is ahead. Can it tell when a slower start is worth waiting for?

We gave [that decision](../reports/gap-match-2026-12-27/plan.json) to Qwen3-14B, a language model acting as our research agent. We were training a smaller model on *War and Peace*. Two runs differed only in how we adjusted the learning rate, which controls how big a change the model makes each time it learns from a batch of examples.

After a short warmup, one recipe kept the rate steady and the other gradually lowered it. At step 960 of 4,800, the steady rate had a slight lead on passages the model hadn’t trained on. Qwen chose it.

We asked again, adding a forecast of how each run would finish. [Qwen switched](../reports/gap-match-2026-12-27/gate.json) to the recipe that lowered the rate. By [the end of training](../reports/gap-match-2026-12-27/trajectories.json), that run was doing better on new passages. Both runs improved more than the forecast suggested. What made it useful was that it anticipated which one would pull ahead.

## Where did the forecast come from?

If you read the same chapter enough times, you might be able to finish whole sentences from memory. Would you be any better at guessing what comes next in a chapter you’ve never read?

We track both kinds of progress as a model trains. We record how well it predicts the text it keeps seeing and how well it predicts passages we’ve set aside. That second measure is called validation loss. It falls as the model gets better at predicting new text.

Together, those records form a training trace. Our [first predictor](../tdmodel/gap_forecast.py) learned from 24 runs where we knew both the early results and the ending. It learned to estimate how much better the model would get on familiar text and how much of that improvement would carry over to new text. Given a recipe and the first 20% of a new run, it could then forecast the final validation loss.

## Did Qwen need the forecast?

Across [32 decisions on two books](../reports/gap-match-2026-12-27/README.md), Qwen did better on average with forecasts. But we could have done just as well by always choosing the higher learning rate and gradually lowering it.

On [six more books](../reports/retrieval-2026-12-29/README.md), Qwen suggested learning rates. When we used forecasts and similar past runs to decide which suggestions to finish, the resulting models did better on all six books than when Qwen made both decisions. Trying a fixed set of rates came very close and cost less.

So we had a way to narrow down a list. **Could the predictor help Qwen write a better recipe in the first place?**

## Letting Qwen design the next experiment

We trained a [new predictor](../reports/recipe-2027-01-01/frozen.json) on 1,536 traces from 40 books. We kept it fixed and tested on [12 new books](../catalog/recipe-20270101/sources.json), eight with an 11-million-parameter model and four with a 40-million-parameter model. For each book we tried a short extract and a longer one containing six times as much text. We gave both the same number of training steps. That meant roughly 25 passes over the short extract and four over the longer one.

We showed Qwen3-32B the first fifth of four runs and asked it to write a training recipe. Qwen chose the optimizer and learning rate. In practical terms, it decided how to update the model after each batch, how big a step to take, how to adjust that step over time and how strongly to discourage large weights.

We ran the same version of Qwen with and without forecasts, matching the training budget and the number of tokens it could use. We trained each distinct recommendation from scratch twice, then tested it on passages we had kept out of the search.

Qwen wrote better first drafts on average without forecasts. It also did better unaided when we let it try three recipes from a list of 16. The draft comparison is exploratory. Our [scoring program](../reports/recipe-2027-01-01/README.md) rejected the formatting around every draft, so we stripped the formatting and scored the recipes as written.

## What if Qwen already has a draft?

We gave both versions of Qwen the same unaided draft, showed them how it was doing and asked them to try a different learning rate. Both saw four possible changes. One version also got forecasts for the draft and the alternatives. The alternatives had no traces of their own yet, so the predictor had to rely on what it saw in similar runs.

On *Sense and Sensibility*, Qwen on its own made the same small reduction for both extracts. With advice it cut the rate by a factor of eight for the short one, which helped the model predict new text. For the longer one it raised the rate, which made predictions worse.

**Compared with revising alone, Qwen did better with advice on all 12 short extracts and worse on all 12 longer ones.** We had asked it to make a change. Across both lengths, simply keeping the first draft worked about as well as revising it with advice.

## How much of that advice came from the traces?

We tried a second predictor that knew the training settings, including how often the model would reread the text, but never saw how the new runs were going. Qwen still saw the early results. It wrote the same recipe with either predictor in [23 of 24 cases](../reports/recipe-2027-01-01/stability.csv). In the one case where the traces changed the recipe, it got worse.

Watching a run start helped us [anticipate how it would finish](../reports/recipe-2027-01-01/diagnosis.json). We still need to show that the agent can use that information to design a better run. The next test should let Qwen keep its draft and ask when the first 20% reveals something surprising enough to justify changing it.

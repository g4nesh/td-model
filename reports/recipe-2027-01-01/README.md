# Can a forecast help Qwen design a training recipe?

[Two-page paper](../../paper/trace-forecast.md) · [Study design](../../docs/recipe-design.md) · [Book list](../../catalog/recipe-20270101/sources.json) · [Frozen predictor](frozen.json) · [Two-seed decisions](stability.csv)

We asked the same Qwen3-32B to propose a recipe, choose what to try next, and revise a common draft. We varied the advice it received. We trained the recommendations and evaluated them on separate test text.

**The forecast was most useful when we asked Qwen to change a learning rate on a small amount of text.** Advice about the alternatives beat unaided revision on every short extract and lost on every longer extract. This pattern held separately on both evaluation seeds. Averaging the two lengths makes advice look better on all 12 books because the gains on short extracts were larger than the losses on long ones. Which case a user faces matters more than that average.

Three checks limit the claim.

- In the revision task, a predictor trained on past settings and outcomes, without early losses as inputs, led Qwen to the same recipe as the trace predictor in 23 of 24 cases. The exception favored the simpler predictor. Both versions of **Qwen** still saw the early losses.
- We specifically asked for a different rate. Keeping the first draft scored 1.7173 against 1.7154 with advice. The paired difference was −0.0019 with a descriptive 95% interval of [−0.0888, +0.1269]. The revision comparison alone exaggerates the gain someone could expect if they were free to keep their draft.
- When writing the original recipe or choosing three new trials, Qwen did better on average without trace forecasts. The evidence does not support routinely adding forecasts to an agent's prompt.

## What changed in an actual recipe?

For *Sense and Sensibility*, the first draft used AdamW, a peak rate of 0.0016, cosine decay and weight decay 0.075. Unaided revision lowered the rate to 0.0011 for both lengths. With forecasts of untried alternatives, Qwen lowered it to 0.0002 for the short extract and raised it to 0.0022 for the longer one. The other settings stayed the same. The resulting test losses went from 2.0551 to 1.6542 on the short extract and from 1.2834 to 1.3690 on the long one.

The only disagreement between settings and trace advice was the short extract of *Tales from Shakespeare*. The rate with trace advice was 0.0002 and loss was 3.1637. With settings advice they were 0.0022 and 1.8584. Even keeping the first draft achieved 2.0324. This one case accounts for the entire difference between these two advice methods. See tasks `b161r0`, `b161r1` and `b573r0` in [recipe choices](extra_paired.csv) and [both fresh fits](stability.csv).

## How to read the results

Test loss is cross-entropy in nats per byte. **Lower is better.** We average the two fresh initializations per recipe, then the two lengths within a book, then the books equally. Changes compare each row with unaided Qwen in the same task. A negative change favors the row. W/T/L counts books with lower, equal or higher mean loss. Intervals resample the 12 books in pairs with replacement 20,000 times (seed 20270101). They describe sensitivity to these books, without correction for exploring many variants. Each search was run once per book and length. The second initialization checks the recommendation, without repeating search.

Fits count the training targets required to deploy one decision, including a full fresh fit. Tokens include Qwen input and output. USD estimates one deployment per task, averaging actual phase times at $4.39 per two-device hour divided equally across cards. See the accounting below. Compare methods within a table. The tables use different budgets.

**Formatting failure in the original generation test.** All 120 first answers included Markdown fences around otherwise valid JSON. The locked parser rejected every one and used the default, giving 1.9137 for each Qwen condition. That comparison cannot distinguish the agents. After seeing ten formatting failures and before opening outcomes, we recorded an amendment to remove one exact pair of outer fences. All 120 original answers parsed without changing a setting or calling Qwen again. The first and third tables are exploratory companion analyses. The menu used separate prompts and conditional probabilities. The original [strict results](summary.json) remain available.

### Write a recipe after seeing four runs, with formatting removed

| Method | Short | Long | Overall | Change vs Qwen [95% interval] | Books W/T/L | Fits | Tokens | USD |
|:--|--:|--:|--:|--:|:--:|--:|--:|--:|
| Qwen alone | 1.9713 | 1.4633 | 1.7173 | — | — | 1.800 | 838.2 | 0.01817 |
| Qwen + observed only | 2.2549 | 1.4623 | 1.8586 | +0.1413 [-0.0158, +0.3122] | 3/6/3 | 1.800 | 838.5 | 0.01822 |
| Qwen + settings forecast | 2.2569 | 1.4701 | 1.8635 | +0.1462 [+0.0000, +0.3090] | 1/8/3 | 1.800 | 838.4 | 0.01815 |
| Qwen + earlier split forecast | 1.9713 | 1.4701 | 1.7207 | +0.0034 [+0.0000, +0.0102] | 0/11/1 | 1.800 | 838.2 | 0.01820 |
| Qwen + shuffled forecasts | 2.0617 | 1.4680 | 1.7648 | +0.0475 [-0.0191, +0.1617] | 1/9/2 | 1.800 | 838.3 | 0.01820 |
| Early validation leader | 2.3534 | 1.4688 | 1.9111 | +0.1938 [+0.0371, +0.3587] | 1/7/4 | 1.800 | 0.0 | 0.01457 |
| Lowest forecast among probes | 2.3437 | 1.4856 | 1.9147 | +0.1974 [+0.0235, +0.3779] | 6/0/6 | 1.800 | 0.0 | 0.01459 |
| Fixed default | 2.3651 | 1.4624 | 1.9137 | +0.1964 [+0.0254, +0.3726] | 8/0/4 | 1.000 | 0.0 | 0.00693 |

### Propose three recipes from a menu of 16

| Method | Short | Long | Overall | Change vs Qwen [95% interval] | Books W/T/L | Fits | Tokens | USD |
|:--|--:|--:|--:|--:|:--:|--:|--:|--:|
| Qwen alone | 1.8093 | 1.4325 | 1.6209 | — | — | 4.800 | 17,222.0 | 0.04603 |
| Qwen + observed and projected | 2.1108 | 1.4946 | 1.8027 | +0.1818 [+0.0617, +0.3226] | 2/0/10 | 4.800 | 17,222.0 | 0.04482 |
| Qwen + observed only | 1.9492 | 1.4305 | 1.6898 | +0.0690 [+0.0116, +0.1569] | 3/2/7 | 4.800 | 17,222.0 | 0.04463 |
| Qwen + settings forecast | 2.1462 | 1.4946 | 1.8204 | +0.1995 [+0.0603, +0.3460] | 2/0/10 | 4.800 | 17,222.0 | 0.04657 |
| Qwen + ranks | 2.1589 | 1.4946 | 1.8267 | +0.2058 [+0.0694, +0.3497] | 1/0/11 | 4.800 | 17,222.0 | 0.04542 |
| Qwen + shuffled forecasts | 1.9188 | 1.4807 | 1.6997 | +0.0788 [+0.0286, +0.1600] | 0/0/12 | 4.800 | 17,222.0 | 0.04601 |
| Use projections directly | 2.1135 | 1.4946 | 1.8040 | +0.1832 [+0.0638, +0.3237] | 1/0/11 | 4.800 | 0.0 | 0.03709 |
| Fixed grid | 2.0436 | 1.4281 | 1.7358 | +0.1149 [+0.0141, +0.2287] | 7/0/5 | 4.000 | 0.0 | 0.03887 |

### Revise the same unaided draft

| Method | Short | Long | Overall | Change vs Qwen [95% interval] | Books W/T/L | Fits | Tokens | USD |
|:--|--:|--:|--:|--:|:--:|--:|--:|--:|
| Qwen alone | 2.5795 | 1.4311 | 2.0053 | — | — | 1.817 | 1,854.5 | 0.01993 |
| Qwen + observed and projected | 1.8844 | 1.5464 | 1.7154 | -0.2899 [-0.4012, -0.1926] | 12/0/0 | 1.817 | 1,854.2 | 0.01993 |
| Qwen + observed only | 2.4595 | 1.4308 | 1.9451 | -0.0602 [-0.1068, -0.0184] | 6/6/0 | 1.817 | 1,854.6 | 0.01993 |
| Qwen + settings forecast | 1.7756 | 1.5464 | 1.6610 | -0.3443 [-0.4607, -0.2362] | 12/0/0 | 1.817 | 1,854.2 | 0.01993 |
| Qwen + shuffled forecasts | 2.0868 | 1.5333 | 1.8100 | -0.1953 [-0.3812, -0.0340] | 9/2/1 | 1.817 | 1,854.5 | 0.01992 |
| Keep original draft | 1.9713 | 1.4633 | 1.7173 | -0.2880 [-0.4305, -0.1509] | 12/0/0 | 1.800 | 838.2 | 0.01817 |
| Use projections directly | 2.1842 | 1.5464 | 1.8653 | -0.1400 [-0.1953, -0.0814] | 10/0/2 | 1.817 | 838.2 | 0.01845 |

## Where the information gets lost

The [trace model](../../scripts/recipe_forecast.py) learns how much validation loss will change after step 320. It uses the recipe, estimated data reuse, the current validation loss, how quickly it is falling and how far it is moving away from training loss. The settings model learns final validation loss using only information available before training. Both are regularized regressions fitted to the same 1,536 earlier runs from 40 books. We froze their coefficients before evaluation. The earlier split model estimates training loss and the validation gap separately.

For an untried recipe we start with its settings forecast. We adjust it by how much the early traces changed our expectations for similar recipes, giving closer learning rates, schedules, optimizers and decay settings more weight. This assumes a surprise in one run carries over to its neighbors. “Observed only” gives Qwen estimates for started recipes. “Observed and projected” also estimates the alternatives. “Shuffled” breaks the association between advice and recipes. The numerical controls use the estimates directly.

We checked this assumption after all decisions were sealed. Across the 20 audited recipes per task, given **each recipe's own** early training, the predictor put pairs in the right final validation order 64.2% of the time. The early validation result alone got 52.8% and settings alone got 52.0%. When only four runs had started and we projected to 16 untried alternatives, the figure was 54.5%, versus 52.0% for settings. The pairs and candidate sets differ. This [diagnostic](diagnosis.json) suggests that the agent loses useful information precisely when it asks about a recipe it has yet to try. It does not establish why Qwen followed any particular suggestion.

## Validation curves in the paper

[Figure 2 data](revision-validation.csv) give the validation loss at each recorded step of fresh training for the unchanged draft (`keep`), unaided revision (`qwen`) and revision with advice on observed and untried recipes (`projected`). Each row averages two starts of the same recipe. Each numeric column names a training step. High reuse means a short extract and low reuse means a longer extract. We kept all 21 readings in the file. Plots begin at the first evaluation after training starts. The insets show the last five evaluations.

For each length and recipe policy, the curve averages 12 books. The shaded band extends one standard error on each side of that mean, computed from the 12 book means at each step. The held-out test scores in [Table 1](../../paper/trace-forecast.md) come from a separate split. Run `.venv/bin/python paper/trace_figures.py --check-private` from the repository root after restoring the original archive to compare the plotted data against all 144 fits. The [plotting code](../../paper/trace_figures.py) also works without the archive by omitting that flag.

## What if we only give advice in some cases?

After seeing the reversal we [replayed](replay.py) the recorded decisions by training length. For short extracts we used advice on observed runs and alternatives. For longer ones we used Qwen's own revision. This averaged **1.6578** with traces or **1.6034** with settings advice, at about 1,854 tokens and 1.817 full fits each. Giving trace advice only on longer extracts instead scored 2.0629. If the longer jobs simply keep the original draft, short-only advice gives 1.6739 with traces and 1.6195 with settings. All [replays](routing.csv) use the same previously trained recipes. The rule was chosen after observing outcomes, so its intervals omit selection uncertainty. This is a lead for replication.

A decisive follow-up would freeze the rule before choosing new books, include intermediate amounts of text, and let the agent keep its draft. Compare that same agent unaided, with settings advice, and with trace advice. Include a fixed rule that maps expected passes to a rate. Count a gain for traces only if they improve test loss beyond the simpler advice at matched budgets. Repeating the search itself with different initial runs would check how often the advice changes a decision.

## Design choices and other options

- **One Qwen model in both conditions.** We used [Qwen3-32B](../agent-2026-12-28/weights.json) in BF16 without thinking mode, revision `9216db5781bf21249d130ec9da846c4624c16137`. Switching LLMs would mix the value of forecasts with a change in the agent. Greedy generation avoids variation from retries. This does not cover other prompts or sampled agents.
- **Two lengths from each book.** We used 65,536 and 393,216 nested training bytes, about 25 and 4.17 passes by volume. Equal steps vary repetition and the material available together. Holding the text fixed and changing the number of steps would instead change the budget. Validation and test each occupy separate 65,536-byte spans. Fresh means excluded from the predictor's history. Qwen may have encountered these works in pretraining.
- **Two Transformer sizes.** Eight books use a 10,848,000-parameter GELU model and four use a 39,987,840-parameter SwiGLU model. Covering more books took priority over running both models on every title. Architecture, scale and book are confounded. Historical Transformers topped out at 10,818,432 parameters, where the forecast's size feature saturates. The older set includes 576 GELU, 576 SwiGLU, 320 causal mixer and 64 EMA SSM runs. Only 64 used flat schedules, all outside the Transformers.
- **Open drafts and bounded alternatives.** Qwen could write four settings with a 96-token cap, or take three turns choosing from a menu. The latter averaged probabilities over four orderings per turn and finished the three suggestions before selecting by validation. Revisions started from the same unaided draft and offered four examples, allowing values outside the list. Asking for a different rate isolates revision but may discourage retaining a good draft. All 120 revised answers were valid. In the main revision comparison only the rate varied.
- **Fresh fits and a shared audit.** We used the same initial weights and batch order within each task's search. We sealed the choices before fresh training, then trained each distinct finalist with seed offsets +100,000 and +200,000. We shared identical fits across policies. Simply scoring the search winner on its original weights would mix selection and retraining. [Stability results](stability.json) include each seed's difference and separate architecture panels.

## Accounting and verification

Each full fit used 1,600 steps of 16 sequences of 64 bytes. The interface admitted readings at steps 0, 80, 160, 240 and 320. Four partial trials plus one final fit cost 1.8 runs. Revision paid for an additional fifth of a run in the two cases where the draft differed from all four trials. The menu paid for three full proposals as well. The fixed grid skipped the initial four trials. Matching Qwen arms received equal training targets, input lengths and output caps. Actual completion lengths and seconds can vary. Simpler controls pay only for work they use.

Prices use the timing of the first fresh fit, test, required training, model calls and prediction overhead. The second fit is an extra evaluation expense. Shared GPUs, timing noise, omitted startup and the exhaustive audit make small price differences unsuitable for savings claims. No 50% end-to-end saving was demonstrated.

The two A100-SXM4-80GB devices completed 480 audit jobs, two additional drafts and 390 fresh fits for 195 distinct task/recipe combinations. All **872** completed, with 1,428,684,800 byte targets and zero incomplete or failed scored fits. The four engineering runs on *The Secret Adversary* are excluded. The agent processed 2,690,890 input tokens and 11,612 output positions across 120 draft calls, 1,728 one-letter menu scores and 120 revision calls. The physical study includes work a deployed policy could skip.

The GPU sample window on January 1, 2027 ran from 19:38:29 to 21:19:30 UTC. Mean utilization was 92.4% and 85.5% across 607 readings per card, median 98% on both. The window implies about $7.39 at the quoted rate, excluding setup, model transfer, pilot and backup. The provider invoice may differ. The environment used Python 3.12.3, PyTorch 2.8.0+cu129, CUDA 12.9 and Transformers 4.57.3. Preflight checked restoration, sibling isolation, eager equality and test purity. The GPU checks included 21 branching tests and six training tests.

The [runbook](../../docs/recipe-design.md) gives full verification commands. The [source hashes and token checks](token-check.json), [revision checks](revision-check.json), [first evaluation](paired.csv), [companion summaries](extra_summary.json), [snapshot manifest](../../catalog/artifact_snapshots/recipe-design-2027-01-01.json) and [publication receipt](../../catalog/artifact_snapshots/recipe-design-2027-01-01.published.json) identify the evidence. The private archive contains 2,763 verified files including the source texts, raw responses, plans, receipts and telemetry. The external Qwen weights are referenced by hash. To check the compact results from the repository root without the archive, run the following with NumPy installed.

```sh
d=reports/recipe-2027-01-01
python -B "$d/verify.py"
python -B "$d/replay.py" | diff - "$d/routing.csv"
```

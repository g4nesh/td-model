# Does a forecast change the recipe Qwen proposes?

This is a prospective engineering study with two distinct comparisons. The paper describes Qwen as a research agent. Here it controls a bounded recipe interface, with no access to test results. The training jobs are small byte Transformers. Qwen3-32B supplies decisions, and its own weights stay fixed.

## Before opening any new validation outcomes

Use the [locked source list](../catalog/recipe-20270101/sources.json) and scripts/recipe_plan.py. Each book has one seed, two nested training spans (65,536 and 393,216 bytes), then two disjoint 65,536-byte validation and test spans. This varies repetition and content together. The first eight books use a 10.848M GELU Transformer. The other four use a 39.99M SwiGLU Transformer. These are distinct tasks, so differences between cohorts cannot isolate scale or architecture. Book 1155 is reserved for engineering checks only.

Each task uses an identical initialization and sampled windows for all recipes, 1,600 steps, 16 sequences of 64 bytes per step and a 5% warmup. Use two A100s, one worker per visible GPU. Verify restoration, sibling isolation, eager equality and test purity on both devices. Complete all four common probes and 16 candidate recipes for auditing. The decision interface only admits observations through step 320. No new outcomes train the forecaster. Set aside the final test partition until decisions are sealed. A fresh seed is shared across all test fits for a given task. Equal choices may share one physical refit.

## Direct test of recipe design

The primary contrast is Qwen with predicted final validation losses for four probes versus the same Qwen with only their early curves. Give each the same task description, probe order, generation cap (96 tokens), and bounds on learning rate, schedule, optimizer and decay. Let it write a full recipe as JSON, including new numerical values. Greedy decoding, no retries. Reject invalid settings and use the same fixed safe default, reporting invalid outputs separately. Charge four 20% probes plus one full fresh fit per arm. Score test loss for the recipe as written. Compare against reusing the best forecasted probe, the early validation leader and a static AdamW cosine recipe. No model-generated code runs.

## Repeated proposal test

Start with the same four probes. In each of three rounds, choose one new recipe from the 16 combinations crossing four rates, two schedules and two optimizers with their respective decay settings. Add that proposal’s first fifth to the history before the next round. At the end, finish all three and take the lowest final validation loss, then refit on the fresh seed. Never use the hidden final value of an eliminated probe for selection. Each replay costs 3.8 full training runs plus the same final refit. The exhaustive collection is an audit, not the deployment cost.

Compare Qwen alone with Qwen given forecasts of both observed and untried recipes. The latter extrapolate from the probes using historical recipe effects. Diagnostic variants include advice on observed runs only, rank advice, a recipe-only prediction without curves, shuffled advice, the numerical rule acting alone and a fixed grid. Use four mirrored option presentations per round and average probabilities. Give Qwen the same input and output token allowance across arms. Preserve conditional letter distributions and timings.

## Interpretation

Lower is better. Report paired differences in final test loss, first averaging the two training sizes within each book. Never treat proposals or repetitions as independent datasets. Show the two cohorts separately, and the paired average over the 12 books as a descriptive summary. Include changed choices, wins, ties, losses, bootstrap sensitivity over books, timing, model tokens and failed jobs. Charge actual inference and prediction overhead separately. Equal training targets and token caps do not imply identical elapsed cost. Compare advice to the same LLM and to simple controls before claiming practical value. All exploratory variants need fresh replication.

## Companion evaluation recorded before looking at outcomes

During generation, the first two tasks produced ten JSON objects enclosed in Markdown fences. The primary parser rejected them all. Keep this strict result intact. In a separate analysis allow one exact outer Markdown fence with no other text, run the same parser on the contents and score the original proposals, charging the original calls. Record the hashes, fallback counts and both sets of choices. This analysis was prompted by observed output formatting.

Also test one round of revision. Start each method with the same draft, the unaided Qwen generation above with this fence handling. If it repeats a probe, reuse that observation. Otherwise also pay for the first fifth of the draft. The updated prompt identifies the draft, shows the observations through 20%, and gives four possible changes in rate, keeping the draft’s other settings. These are examples and the agent can write its own numbers. Ask it to try a different learning rate. Record repeats and score them as written. The agent may change optimizer, schedule or decay. Start the answer with a common opening brace and allow up to 96 model tokens. An invalid revision keeps the draft.

Compare Qwen alone with Qwen receiving projected losses for the four alternatives and forecasts on observed runs. Also try observed forecasts alone, settings-only forecasts, shuffled advice, directly taking the most promising projected alternative, and keeping the first draft. Paired Qwen revision prompts have identical token counts and generation caps. The four example rates are 0.0002, 0.00055, 0.0011, 0.0022 with 0.0008 replacing any already observed. Projected alternatives always refer to untried recipes. No validation endpoints, test results or new fitting of the forecaster enter revision. Freeze every decision before test training. Share identical fresh fits across studies and always charge one per use. Report both companion analyses separately as exploratory.

## Stability check

In addition to the locked fresh fit (search seed + 100,000), retrain every distinct finalist once more (search seed + 200,000) without changing the selections. Evaluate on the same test text. Preserve first-seed results, report the second separately and average both within task as a sensitivity check. The second fit is an evaluation expense for each arm, outside the one-deployment replay budget. It measures sensitivity to retraining the recommendation. The search itself is still performed only once per context.

## Reproduction notes

The [report directory](../reports/recipe-2027-01-01/) contains the frozen model and compact tables. Retain the primary and companion results separately. Restore the private data bundle into a clean checkout to verify the existing run. The source catalog contains each Gutenberg URL and the byte offsets and hashes of the texts used here. The [Qwen weight manifest](../reports/agent-2026-12-28/weights.json) identifies the external model. The verification tools read these artifacts without fitting new models.

```sh
d=runs/recipe-2027-01-01
python -m scripts.experiment_archive restore --tag recipe-design-2027-01-01
python -m scripts.recipe_verify "$d"
python -m scripts.recipe_revision audit "$d"
out=$(mktemp -d)
python -m scripts.recipe_results "$d" "$out"
python -m scripts.recipe_companion report "$d" "$out"
python -m scripts.recipe_stability report "$d" "$out"
python -m scripts.recipe_diagnosis "$d" "$out"
```

To replay tokenization as well, add `--tokenizer model` to recipe_verify and `--model model` to recipe_revision audit, using the pinned Qwen directory. The study uses local weights and offline inference. Regenerating frozen.json from scratch also requires the historical archives named by recipe_forecast.py. Use the saved coefficients to avoid numerical differences across libraries. Check source and data hashes before running.

For a new collection use a separate working directory with the source, data, verified weights and just the input plans. Start with a clean output directory to keep attempts distinct. In this study bank.json is the stable concatenation of core.json and large.json, with all four P probes for every task moved to the front. For the preflight the first card tests GELU and the second tests SwiGLU. Both cards run the pilot first. Inspect those receipts before launching the bank. Only run the following on the dedicated two-device host with a compatible Python environment.

```sh
set -e
d=runs/recipe-2027-01-01
mkdir -p work
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for i in 0 1; do
  CUDA_VISIBLE_DEVICES=$i python -m scripts.recipe_train "$d/profile.json" "$d/initial" --preflight --worker "$i" --workers 2
  CUDA_VISIBLE_DEVICES=$i python -m scripts.recipe_train "$d/pilot.json" "$d/pilot" --worker "$i" --workers 2
done
```

After inspection, run the following under a durable process supervisor. The collectors, Qwen and the continuation process each write progress. Monitor the logs for errors. If a producer fails, repair or resume it before proceeding. File locks protect each fit. A partial cohort is insufficient to make a final comparison.

```sh
for i in 0 1; do
  CUDA_VISIBLE_DEVICES=$i python -u -m scripts.recipe_train "$d/bank.json" "$d/bank" --worker "$i" --workers 2 >"work/bank$i.log" 2>&1 &
done
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -u -m scripts.recipe_search "$d" model --batch-size 2 >work/search.log 2>&1 &
python -u -m scripts.recipe_finish "$d" model >work/finish.log 2>&1
wait
```

The coordinator uses GPU 1 for revisions after its assigned bank rows finish. It can take later rows from the other shard. While Qwen shares GPU 0 with the first collector, measured wall times include contention. Do not interpret a sum of individual durations as a rental bill. Test refits run after the choices are locked. The 480 complete curves are an auditing expense. A real agent following the same decision rule could stop the discarded trials earlier.

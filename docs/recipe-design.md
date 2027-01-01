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

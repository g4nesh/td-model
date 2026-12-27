# Long-horizon transfer and shortlist protocol

This engineering pilot asks two separate questions. Can five observations forecast a whole validation curve? Can a cheap forecast keep the eventual winner when only two of six configurations advance? The target is mean cross-entropy in nats per byte. Perplexity is its exponential. We do not observe a reference distribution for KL divergence.

## Before the suffix

* The [plan](plan.json) and adaptive method were pinned in a0598e9 before training the 24 target prefixes. The previous GRU reference and the same adaptive rule reproduce the 96 historical forecasts byte-for-byte as numeric JSON values on the fitting machine. The previous study's retrospective choice gets its first prospective test here.
* Each panel uses one fresh seed, shared across three peak rates and two schedules. The six candidates share initialization and training-example order. A/B use a 4.68M gated CNN and C/D a 4.76M rotary decoder, with 6,400/12,800 updates respectively. Both architectures are new to these fits. Convolutions and attention as broader families have prior project history. Architecture, scale, duration and seed change together relative to the earlier cohort.
* The new [remaining-gain fit](gain.json), candidate-ranking policy and prompts were fixed in 5fb8e95 before suffixes. The common fit uses 16 historical development and 96 earlier evaluation curves, now all training data. Ridge jointly predicts 16 improvements from current/initial loss, relative change, log duration, schedule, log LR and six speed/shape features. Its control omits the intermediate losses and derived speed features. Nearest-neighbor transfer is another control. The model never sees architecture as an input. There are only two historical durations, 1,600 and 3,200. This is deliberate extrapolation.
* State PCA uses four gradient/Adam snapshots from the visible prefix with the original feature names. The shared core field denotes convolutional or attention blocks for these architectures. Other methods require no optimizer state. Evaluate the frozen adaptive rule against every control, including a floor-plus-power fit from the four post-initialization losses and a persistence ranking by current loss.
* The screen averages endpoint ranks of adaptive, gain ridge, neighbors, power and persistence, breaking ties by run ID. Keep the first two per panel. A 16-point forecast is issued once per run. Validation measurements at 25%, 30%, …, 100% are unavailable until after all forecasts are committed.

## Local language-model amendment

External GPT inference on the private prefixes was blocked by automatic approval review. A synthetic interface check used no experiment data. The executed comparison uses [Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B/tree/40c069824f4251a91eefaf281ebe4c544efd3e18) locally on the same two GPUs. The gate's legacy field named `frontier` holds the digest of the Qwen report. No frontier GPT result is implied.

There are four arms with two matched pseudorandom orders (71, 93), one prompt per panel and order. Greedy BF16 inference uses no tools or reasoning mode. Each digit is predicted under a fixed JSON grammar with four decimal places and a range of 0 to 9.9999. An arm's point prediction averages the two orders. Report each order separately as a sensitivity check. Orders are repeated measurements of the same panels.

| Input to Qwen | All candidates | Screened only |
| --- | --- | --- |
| Prefix, configuration and task | raw | short |
| Same plus four numerical forecasts at 50%, 75%, 100% | assisted | short assisted |

Report full-pool and matched-eight errors separately. Two-candidate prompts can rerank the survivors but cannot recover a discarded winner. Compare top-one regret, best-of-two regret, winner retention, the rank based on 20% loss and exact uniform random selection. Separately count input and output tokens. The grammar fixes output length. GPU batches mix raw and assisted prompts of the same pool size and pad inputs. Token volume does not measure latency or cost.

## Interpretation

Each complete run has equal weight, equivalent to equal panels here. A 5% endpoint perplexity hit means an absolute relative difference at most 0.05. A whole-curve hit needs all 16 points within that margin. No tuning on the suffixes, seed-level significance test or post hoc winner promotion. No target is actually pruned. With equal cost per step within a panel, advancing two after 20% would require 46.67% of the update budget. This excludes historical data, predictor expense, state measurement, inference and operational overhead. A live savings claim requires a separate cost-matched experiment.

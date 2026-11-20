# Real GPU feasibility experiment

This is the bounded, executable follow-up to the broader experiment proposal.
On **2026-11-20**, CUDA integrity tests, both runtime profiles, and the small-model
development signal gate passed on the user's existing RTX 4090 pod. The
48-parent, 288-branch collection and fixed held-out evaluation completed with
no failed branches. The selected tree matched the training-selected constant
2x LR action on every held-out cohort, showing no benefit over that baseline.
[Execution receipts](../reports/gpu-2026-11-20/README.md) record the measurements,
resource ledger, and preservation status. The original cloud SSH route failed;
the current Mac key was rejected by the new pod, so the user's authenticated
web terminal and Jupyter service supplied access. No access settings were
changed. Passing engineering checks does not establish predictor effectiveness
or compute savings.

## Question and fixed design

Can a small numerical predictor choose a useful learning-rate intervention on
unseen recipes, and does that frozen predictor transfer to a larger model of
the same architecture family?

| Dimension | Prespecified setting |
| --- | --- |
| Data | Official WikiText-2 raw publisher splits, byte tokenizer |
| Small / large models | 891,648 / 3,356,160 parameters; widths 128 / 256; four layers, four heads, dropout 0.1 |
| Context / batch / horizon | 256 bytes / 8 sequences / 1,000 updates for both sizes |
| Base learning rates | 0.0003, 0.0006, 0.0012, 0.0024 |
| Base weight decay | 0.03, 0.1, 0.3 |
| Replicates | Two initial training seeds per recipe and size |
| Intervention | Persistent LR multiplier 0.5, 1, or 2; unchanged weight decay |
| Main workload | 48 parents; 288 branch outcomes at 30% and 60%, or 144 at 50% |
| Initial budget | 14,400 seconds of orchestrator elapsed time, including profiling |

Recipe indices use LR-major order. Seeds are `101 + 17 * recipe_index` and
`202 + 17 * recipe_index`. Small-model recipe indices 3 and 8 are validation,
1 and 10 are test, and the remaining eight are training. Every larger-model
parent is test-only. Replicates, checkpoints, and sibling actions remain in
the same split. Larger-model results distinguish training recipes, development
recipes, and recipes unseen at both sizes. Two validation recipe groups cannot
support credible calibrated 90% prediction intervals.

Each original-RNG unchanged branch must reproduce its parent continuation.
The full checkpoint includes model, optimizer moments, schedule, data sampler,
and CPU/CUDA random states. A separate development signal check repeats the
three actions under three new paired continuation seeds, in addition to the
original continuation. Each seed has its own unchanged control. These runs and
timing profiles are excluded from fitting and final evaluation. Three seeds at
one checkpoint provide a limited description of response noise.

The metric is validation cross-entropy in nats per byte. Test text is reserved
and is not used to select actions. This is one small-model, one-domain study;
successful results would not establish foundation-scale transfer or savings
for an autoresearch system.

## Data and reproducibility

`python -m tdmodel.textdata --output data/gpu-poc-text` fetches the official
`Salesforce/wikitext` repository at revision
`b08601e04326c79dfdd32d625aee71d232d685c3` and verifies source SHA256 values.
The already prepared local directory includes the original Parquet artifacts,
rendered text, source card, attribution, document offsets, overlap audit, and
hash manifest. UTF-8 text totals 10,927,796 training bytes, 1,145,547 validation
bytes, and 1,289,123 test bytes. Missing row delimiters are restored explicitly.

No exact detected articles, article titles, or lines at least 80 bytes long were
shared across splits. This does not rule out paraphrase or partial passages.
The publisher links CC BY-SA 3.0; conflicting Hugging Face card prose is retained
in the attribution rather than silently resolved. Keep attribution with data.

## Provisioning and launch

Use an isolated directory on the supplied GPU host. Inspect `nvidia-smi`, running
jobs, free disk, Python, PyTorch, and CUDA availability before launching. Reuse
an existing compatible CUDA PyTorch installation through a new virtual
environment, or install the official build appropriate for the inspected host.
Do not replace system packages or interrupt unrelated workloads. This runner
uses one selected GPU in float32; it does not support AMP or distributed runs.

Copy package code, `pyproject.toml`, tests, and the prepared text directory. Do
not copy the multi-gigabyte public corpus, private keys, old checkpoints, or
unrelated run artifacts. Credentials stay outside the repository.

From the new checkout with the environment activated:

```bash
python -m pip install -e '.[test]'
python -m pytest tests/test_branching.py tests/test_gpu_poc.py tests/test_poc_evaluation.py
python -m tdmodel.gpu_poc plan --output runs/gpu-poc-v1
python -m tdmodel.gpu_poc profile --output runs/gpu-poc-v1
python -m tdmodel.gpu_poc collect --output runs/gpu-poc-v1
```

For the first run, inspect the small-model `signal-summary.json` after profiling
and before invoking `collect`: check whether action effects are discernible
relative to continuation variation. The operator can do this without another
user approval. Avoid adjusting the study using larger-model outcome labels.
`all` combines profiling and collection without this inspection pause and is
therefore not the recommended first launch. Each model-size profile and the
development noise check has a five-minute maximum, within the overall budget.
The profiles measure complete 1,000-step parents and three continuations from
50%, including restoration and I/O. The orchestrator scales those measured
times to the full matrix, adds a 25% margin and 60 seconds, and selects two
checkpoints if they fit or one if necessary. If neither fits, it stops and
records the estimate; it never silently drops held-out recipe coverage.
Large-model profiles are for runtime, memory, and restoration only, not for
tuning predictors or actions using held-out benefits.

Time limits are cooperative between updates and evaluation batches. A kernel,
file operation, or cleanup can exceed the deadline. An external process
watchdog can provide an additional bound, but killing a process makes its
active budget ledger require explicit reconciliation. This software does not
stop or deallocate the GPU provider's instance, so provider billing can continue.

The output plan binds code, data hashes, protocol, and budget. Completed parent
shards can be reused only under the same plan; incomplete or failed shards
remain on disk and block automatic retry. Original elapsed time is charged
when resuming. A missing or unclosed budget ledger is not treated as free work.
Do not edit ledgers to erase failed work. A parent divergence or restoration
failure stops this initial collector for diagnosis.

## Evaluation and decision

After complete collection, create the POC split using the saved collection
decision and evaluate:

```bash
python -m tdmodel.poc_evaluation split runs/gpu-poc-v1/records.jsonl runs/gpu-poc-v1/split.json --collection-decision runs/gpu-poc-v1/collection-decision.json
python -m tdmodel.poc_evaluation evaluate runs/gpu-poc-v1/records.jsonl runs/gpu-poc-v1/split.json runs/gpu-poc-v1/evaluation
```

Fit only on small-model training groups, select with small-model validation
groups, and freeze choices and predictions before scoring test labels.

Compare unchanged training, the best constant action chosen from training
groups, nearest-case retrieval, configuration-only trees, and history-aware
trees. Report final-horizon action regret, harmful choices versus unchanged,
benefit error, action ranking, oracle headroom, group counts, and failures.
Uncertainty must resample whole recipe groups, not individual correlated
branches. Report separate results for the scale-transfer cohorts.

A predictor must improve decisions over the constant-action baseline; simply
learning that one action usually wins is not evidence that contextual training
state is valuable. Failed branches and incomplete action sets must remain
visible in coverage reports. Offline branch prediction does not measure online
compute savings. Closed-loop agent experiments require a later, separately
budgeted test including probes, failed runs, and predictor costs.

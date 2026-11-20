# Shared implementation contract

Implementation date: November 19, 2026 (America/Phoenix). All modules use Python 3.11+ and live under `tdmodel`. Raw corpora, normalized data, models and run outputs live under ignored `data/` and `runs/`. Never overwrite user data silently. Standard library is preferred for ingestion. NumPy/scikit-learn are the baseline dependencies; PyTorch is optional for the branch runner.

The normalized interchange is JSON Lines, one run and one metric per record. Required structure:

```json
{
  "schema_version": 1,
  "run_id": "source:stable-id:metric",
  "group_id": "source:parent-or-config-without-seed",
  "parent_run_id": null,
  "source": {"name": "source", "url": "https://...", "revision": "pinned revision or artifact identifier", "artifact_sha256": "64 hex digits", "license": "declared license or unspecified"},
  "experiment_type": "pretraining",
  "model": {"family": "family", "parameter_count": 1000000},
  "dataset": {"name": "dataset", "version": "unknown", "tokenizer": "unknown"},
  "recipe": {"optimizer": "adamw", "learning_rate": 0.001},
  "recipe_family": "adamw",
  "metric": {"name": "loss", "split": "validation", "direction": "min", "unit": "nats_per_token"},
  "budget": {"axis": "steps", "planned": null},
  "curve": [{"step": 1.0, "value": 2.0}, {"step": 2.0, "value": 1.0}],
  "outcome": {"status": "unknown", "value": 1.0},
  "provenance": {"kind": "measured", "filtered_failures": false, "checkpoint_state": "none"},
  "metadata": {}
}
```

Experiment types: `pretraining`, `finetuning`, `supervised_benchmark`, `controlled_intervention`, `synthetic_benchmark`. Provenance kinds: `measured`, `synthetic`, `derived`. Statuses: `completed`, `failed`, `censored`, `unknown`. `unknown` means observed endpoint, not certified completed planned budget. Metric and dataset identity must remain separate; never pool raw targets just because both are called loss. Curve step must strictly increase; invalid/nonfinite points are rejected or explicitly logged in ingestion audit, never silently replaced. Endpoints are not input features. Prefix generation occurs only after run/group splits.

Shared root module `tdmodel.schema` will provide `canonical_hash(obj)`, `validate_record(record)`, `read_jsonl(path)` iterator, `write_jsonl(path, records)`, `task_key(record)`, `recipe_id(record)`. `validate_record` raises ValueError, returns record on success. `task_key` combines source name, experiment type, model family, dataset identity, metric identity and budget axis, excluding model size and recipe values to allow those transfer studies. Training can select a task key; no accidental heterogeneous pooling. Group IDs must keep siblings, metrics from the same trajectory and replicated configs together. Normalization/deduplication in core also connects aliases with same content.

Importer modules expose `fetch_and_normalize(output_dir: Path, **kwargs) -> dict` and save `records.jsonl` plus `manifest.json` with URLs, immutable revisions/hashes, counts and limitations. HTTP downloads atomic, byte-capped, retry bounded. Source adapters should work on local fixture inputs too; add meaningful tests. CLI integration is owned by root; communicate exact call signatures. Avoid editing files owned by other agents.

Baseline module exposes `run_experiment(records_path, split_path, output_dir, **kwargs)`. Split manifest contains `assignments` mapping run_id to `train`, `validation`, `test`, plus schema/version, corpus_sha256, seed, strategy and counts. Features only recipe/config + observed prefix; group IDs/source labels are not arbitrary predictor features. Trained preprocessing only on train, calibration on validation, test once; task selection separate. Report data hashes, seeds, grouped metrics, failure/censoring exclusion counts, ranking vs comparable horizon. Synthetic data excluded by default.

Branch module standalone CLI allowed. It must save complete state, prove unchanged resume equivalence and sibling isolation, record exact action semantics, measured compute and failure states, support small deterministic CPU smoke and config-driven real-text local runs. Training synthetic demo tokens is an engineering smoke only, tagged synthetic. No paid cloud jobs.

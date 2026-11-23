"""Command-line entry points. Every experiment writes its own immutable output directory."""
from __future__ import annotations
import argparse
import importlib
import json
import sys
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(prog="tdmodel")
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("ingest", help="Fetch and normalize one public source")
    ingest.add_argument("source", choices=["ncpl", "delphi", "pd1", "lcbench", "benchmarks"])
    ingest.add_argument("--output", type=Path, required=True)
    ingest.add_argument("--revision")
    assemble = commands.add_parser("assemble", help="Deduplicate, group aliases and partition experiment/recipe families")
    assemble.add_argument("inputs", nargs="+", type=Path)
    assemble.add_argument("--output", type=Path, required=True)
    audit = commands.add_parser("audit")
    audit.add_argument("records", type=Path)
    audit.add_argument("--output", type=Path)
    split = commands.add_parser("split")
    split.add_argument("records", type=Path)
    split.add_argument("--output", type=Path, required=True)
    split.add_argument("--seed", type=int, default=17)
    split.add_argument("--test-fraction", type=float, default=.15)
    split.add_argument("--validation-fraction", type=float, default=.15)
    split.add_argument("--holdout-field")
    split.add_argument("--holdout-values", nargs="+")
    split.add_argument("--minimum-test-value", type=float)
    train = commands.add_parser("train")
    train.add_argument("records", type=Path)
    train.add_argument("--split", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--config", type=Path)
    train.add_argument("--task")
    forecast = commands.add_parser("forecast", help="Run fixed-prefix retrospective forecasting baselines")
    forecast.add_argument("records", type=Path)
    forecast.add_argument("--config", type=Path, required=True)
    forecast.add_argument("--output", type=Path, required=True)
    predict = commands.add_parser("predict")
    predict.add_argument("model", type=Path)
    predict.add_argument("records", type=Path)
    predict.add_argument("--output", type=Path, required=True)
    predict.add_argument("--target-step", type=float, help="Explicit common query horizon; otherwise use each planned budget")
    smoke = commands.add_parser("branch-smoke")
    smoke.add_argument("--output", type=Path, required=True)
    collect = commands.add_parser("collect")
    collect.add_argument("--config", type=Path, required=True)
    collect.add_argument("--output", type=Path, required=True)
    collect.add_argument("--preflight", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "ingest":
            options = {"revision": args.revision} if args.revision else {}
            if args.source in {"ncpl", "delphi"}:
                module = importlib.import_module("tdmodel.ingest_" + args.source)
                result = module.fetch_and_normalize(args.output, **options)
            else:
                from . import ingest_benchmarks
                if options:
                    raise ValueError("Benchmark revisions are pinned in catalog/benchmark_sources.json")
                sources = ("pd1", "lcbench") if args.source == "benchmarks" else (args.source,)
                result = ingest_benchmarks.fetch_and_normalize(args.output, sources=sources)
        elif args.command == "assemble":
            from .corpus import assemble
            result = assemble(args.inputs, args.output)
        elif args.command == "audit":
            from .corpus import audit
            from .schema import write_json
            result = audit(args.records)
            if args.output:
                if args.output.exists():
                    raise FileExistsError(args.output)
                write_json(args.output, result)
        elif args.command == "split":
            from .splits import make_split
            result = make_split(args.records, args.output, seed=args.seed, test_fraction=args.test_fraction,
                                validation_fraction=args.validation_fraction, holdout_field=args.holdout_field,
                                holdout_values=args.holdout_values, minimum_test_value=args.minimum_test_value)
            result = {k:v for k,v in result.items() if k not in {"assignments", "group_assignments"}}
        elif args.command == "train":
            from .baselines import run_experiment
            config = json.loads(args.config.read_text()) if args.config else {}
            if args.task:
                config["task"] = args.task
            result = run_experiment(args.records, args.split, args.output, **config)
        elif args.command == "forecast":
            from .forecasting import run_experiment
            result = run_experiment(args.records, args.output, json.loads(args.config.read_text()))
        elif args.command == "predict":
            from .baselines import predict_records
            from .schema import read_jsonl, write_json
            if args.output.exists():
                raise FileExistsError(args.output)
            records = list(read_jsonl(args.records))
            result = predict_records(args.model, records, target_steps=[args.target_step] * len(records) if args.target_step is not None else None)
            write_json(args.output, result)
        elif args.command in {"branch-smoke", "collect"}:
            from . import branching
            if args.command == "branch-smoke":
                result = branching.run_smoke(args.output)
            else:
                config = json.loads(args.config.read_text())
                result = branching.preflight(config) if args.preflight else branching.collect(config, args.output)
        print(json.dumps(result, indent=2, default=str, allow_nan=False))
        return 0
    except (ValueError, OSError, ImportError) as exc:
        print(f"tdmodel: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

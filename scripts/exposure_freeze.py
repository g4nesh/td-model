"""Bind the new design to the exact earlier search predictors before training."""
import argparse
from pathlib import Path
import subprocess

from scripts import agent_qwen, exposure_bank as bank, exposure_search as search
from tdmodel.horizon_metrics import check, read
from tdmodel.trajectory_collect import file_sha, write_json

HISTORY = "986a90e3601a77193d4acb14dcc79075a10342ffe94ae5a074d497df86b53261"
PRIOR = Path("reports/agent-2026-12-28/freeze.json")
RULES = Path("docs/exposure-search.md")


def plan(source, history):
    prior = read(PRIOR)
    check(prior["history"] == HISTORY == file_sha(history) and prior["revision"] == agent_qwen.REV
          and prior["rates"] == list(bank.RATES), "Wrong historical model or rates")
    paths = sorted(set(prior["sha256"]) | set(bank.SOURCES) | set(search.source_hashes()) |
                   {"scripts/exposure_freeze.py", "scripts/agent_pipeline.py",
                    "configs/branch_smoke.json", str(RULES), "catalog/exposure-text-20261228/sources.json"})
    hashes = {p: file_sha(Path(p)) for p in paths}
    check(all(hashes[k] == v for k, v in prior["sha256"].items()), "Original predictor changed")
    return dict(source=source, rules=RULES.read_text(), model=agent_qwen.MODEL, revision=agent_qwen.REV,
                parent=file_sha(PRIOR), history=HISTORY, rates=list(bank.RATES),
                rows=[bank.row(d, 0) for d in bank.CORPORA], sha256=hashes,
                policies=list(search.POLICIES), primary=search.PRIMARY, challenger="split_low_reuse",
                deployment_seeds=[bank.row(d, 0, True)["seed"] for d in bank.CORPORA],
                caps=list(search.CAPS), reserve=search.RESERVE)


def verify(root):
    frozen = read(root/"freeze.json")
    check(frozen == plan(frozen["source"], root/"history.json"), "Plan mismatch")
    for dataset in bank.CORPORA:
        bank.text.load_subset(bank.row(dataset, 0))
    print("Verified frozen plan", file_sha(root/"freeze.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        verify(args.root)
    else:
        source = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        frozen = plan(source, args.root/"history.json")
        subprocess.run(["git", "diff", "--exit-code", "HEAD", "--", *frozen["sha256"]], check=True)
        subprocess.run(["git", "ls-files", "--error-unmatch", "--", *frozen["sha256"]],
                       check=True, stdout=subprocess.DEVNULL)
        write_json(args.root/"freeze.json", frozen)
        verify(args.root)

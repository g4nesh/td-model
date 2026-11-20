#!/usr/bin/env python3
"""Restore the full cloud experiment snapshot into this local checkout."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", help="Defaults to the committed latest artifact snapshot")
    parser.add_argument("--skip-install", action="store_true", help="Use an already configured .venv")
    args = parser.parse_args()
    if sys.version_info < (3, 11):
        raise SystemExit("Use Python 3.11 or newer for this project (for example python3.12).")
    if not shutil.which("gh"):
        raise SystemExit("GitHub CLI is needed for private release downloads. Install gh, then authenticate to g4nesh/td-model and rerun.")
    access = subprocess.run(["gh", "api", "repos/g4nesh/td-model", "--jq", ".full_name"], capture_output=True, text=True)
    if access.returncode or access.stdout.strip() != "g4nesh/td-model":
        raise SystemExit("GitHub CLI cannot read the private repo. Run gh auth login locally with the owning GitHub account, then rerun.")
    python = ROOT / ".venv" / "bin" / "python"
    if not python.exists():
        venv.EnvBuilder(with_pip=True).create(ROOT / ".venv")
    if not args.skip_install:
        subprocess.run([str(python), "-m", "pip", "install", "-e", ".[ingest,test,train,sync]"], cwd=ROOT, check=True)
    latest = json.loads((ROOT / "catalog" / "artifact_snapshots" / "latest.json").read_text())
    tag = args.tag or latest["tag"]
    subprocess.run([str(python), str(ROOT / "scripts" / "experiment_archive.py"), "restore", "--tag", tag], cwd=ROOT, check=True)
    print("\nAll archived data and experiment outputs are now verified in:", ROOT)
    print("Read AGENTS.md and docs/local-handoff.md before continuing the GPU study.")
    print("SSH key available on this machine:", (Path.home() / ".ssh" / "id_ed25519").is_file())


if __name__ == "__main__":
    main()

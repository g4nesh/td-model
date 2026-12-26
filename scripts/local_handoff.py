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
    parser.add_argument("--tag", help="Restore only this tag. The default restores the base and its supplements.")
    parser.add_argument("--skip-install", action="store_true", help="Use an already configured .venv")
    args = parser.parse_args()
    if sys.version_info < (3, 11):
        raise SystemExit("Use Python 3.11 or newer for this project (for example python3.12).")
    index = ROOT / "catalog" / "artifact_snapshots"
    latest = json.loads((index / "latest.json").read_text())
    tag = args.tag or latest["tag"]
    publication = index / f"{tag}.published.json"
    receipt = json.loads(publication.read_text()) if publication.exists() else {}
    if receipt.get("transport") == "git-lfs":
        check = subprocess.run(["git", "lfs", "version"], capture_output=True)
        if check.returncode:
            raise SystemExit("Git LFS is needed. On a Mac with Homebrew, run brew install git-lfs, then rerun this script.")
        access = subprocess.run(["git", "ls-remote", "--heads", receipt["repository_url"], receipt["branch"]], capture_output=True, text=True)
        if access.returncode or access.stdout.split()[0:1] != [receipt["commit"]]:
            raise SystemExit("Cannot verify the private artifact branch using this machine's Git credentials. Restore repository access, then rerun.")
    else:
        if not shutil.which("gh"):
            raise SystemExit("GitHub CLI is needed for this release snapshot. Install gh and enable access to g4nesh/td-model, then rerun.")
        access = subprocess.run(["gh", "api", "repos/g4nesh/td-model", "--jq", ".full_name"], capture_output=True, text=True)
        if access.returncode or access.stdout.strip() != "g4nesh/td-model":
            raise SystemExit("GitHub CLI cannot read the private repo. Run gh auth login locally with the owning GitHub account, then rerun.")
    python = ROOT / ".venv" / "bin" / "python"
    if not python.exists():
        venv.EnvBuilder(with_pip=True).create(ROOT / ".venv")
    if not args.skip_install:
        subprocess.run([str(python), "-m", "pip", "install", "-e", ".[ingest,test,train,sync]"], cwd=ROOT, check=True)
    tags = [tag] if args.tag else [tag, *latest.get("supplements", [])]
    for snapshot in tags:
        subprocess.run([str(python), str(ROOT / "scripts" / "experiment_archive.py"), "restore",
                        "--tag", snapshot], cwd=ROOT, check=True)
    print("\nVerified requested snapshots in", ROOT, tags)
    print("Read AGENTS.md and docs/local-handoff.md before continuing the GPU study.")
    print("SSH key available on this machine:", (Path.home() / ".ssh" / "id_ed25519").is_file())


if __name__ == "__main__":
    main()

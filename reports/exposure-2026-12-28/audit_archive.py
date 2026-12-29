"""Stream the raw archive to recheck the decision ledger without extracting checkpoints.

Run with PYTHONPATH=. from the project root. The optional --export writes the
choice seal and compact first-round audit only if absent. Existing evidence
is compared, never overwritten.
"""
import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path, PurePosixPath
import tarfile
from unittest.mock import patch

import zstandard

from scripts import agent_search, agent_results, exposure_search, experiment_archive as archive
from scripts import retrieval_policies

HERE = Path(__file__).resolve().parent
TAG = HERE.name
ROOT = f"runs/{TAG}/"


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def load_archive(folder):
    receipt = json.loads((HERE / "receipt.json").read_text())
    manifest = folder / f"{TAG}.files.json"
    check(archive.sha(manifest) == receipt["files"]["catalog/" + manifest.name], "Manifest changed")
    entries = {x["path"]: x for x in json.loads(manifest.read_bytes())["files"]}
    parts = [folder / f"experiments.tar.zst.part-{i:04d}" for i in range(14)]
    records, hashes = {}, {}
    with io.BufferedReader(archive._PartStream(parts)) as raw, \
            zstandard.ZstdDecompressor().stream_reader(raw) as reader, \
            tarfile.open(fileobj=reader, mode="r|", bufsize=1024**2) as stream:
        for m in stream:
            check(m.isfile() and m.name in entries and m.name not in hashes, m.name)
            entry = entries[m.name]
            check(m.size == entry["bytes"], m.name)
            source, digest = stream.extractfile(m), sha256()
            key = m.name.removeprefix(ROOT)
            if (key.endswith(".json") and (
                    key in {"choices.json", "history.json", "inference-lock.json", "weights.json"}
                    or key.startswith(("agent/", "search/final/", "deploy/test/", "deploy/final/",
                                       "logs/", "search/complete", "deploy/complete"))
                    or key in {"profile0/verify.json", "profile0/profile.json",
                               "profile1/verify.json", "profile1/profile.json"})):
                check(m.size < 2_000_000, key)
                content = source.read()
                digest.update(content)
                records[key] = content
            else:
                for block in iter(lambda: source.read(1024**2), b""):
                    digest.update(block)
            hashes[m.name] = digest.hexdigest()
            check(hashes[m.name] == entry["sha256"], m.name)
    check(len(entries) == len(hashes) == 8013, "Archive coverage")
    for local, member in [("freeze.json", "freeze.json"), ("decisions.csv", "report/decisions.csv"),
                          ("deployment-budget.json", "deployment-budget.json")]:
        check(archive.sha(HERE / local) == hashes[ROOT + member], member)
    check(receipt["files"]["summary.json"] == hashes[ROOT + "report/summary.json"], "Summary")
    print(f"Verified {len(hashes)} entries including {sum(k.endswith('.pt') for k in hashes)} checkpoints.")
    return records, {k.removeprefix(ROOT): v for k, v in hashes.items() if k.startswith(ROOT)}


def check_physical(records, choices):
    """Use the original aggregation code with only in-memory, hash-checked records."""
    class Directory(PurePosixPath):
        def glob(self, pattern):
            return (Directory(k) for k in records if Directory(k).parent == self
                    and Directory(k).match(pattern))

    physical = agent_results.physical(Directory("."), set(choices["queries"]))
    expected = json.loads((HERE / "receipt.json").read_text())["summary"]["physical"]
    check(physical == expected, "Physical accounting")
    for i in range(2):
        preflight = json.loads(records[f"profile{i}/verify.json"])
        check(preflight["status"] == "passed" and preflight["atol"] == preflight["rtol"] == 0,
              "Restoration preflight")
        print(f"Verified GPU {i} preflight", preflight["runtime"])


def audit(records, hashes):
    choices = json.loads(records["choices.json"])
    freeze = json.loads((HERE / "freeze.json").read_text())
    budget = json.loads((HERE / "deployment-budget.json").read_text())
    check(hashes["choices.json"] == budget["choices"] and hashes["freeze.json"] == choices["freeze"]
          and hashes["history.json"] == freeze["history"] and
          hashes["inference-lock.json"] == choices["inference_lock"], "Choice seal")
    for path, sha in hashes.items():
        if path.startswith("agent/") and path.endswith(".json"):
            name = Path(path).name
            if name.startswith("startup-"):
                continue
            check(choices["queries"].get(name[:-5], choices["traces"].get(name)) == sha, path)
    selector = retrieval_policies.build(json.loads(records["history.json"]))
    panels, candidates = {}, {}
    with (HERE / "decisions.csv").open() as ledger, exposure_search.binding(), \
            patch.object(agent_results, "read", lambda path: json.loads(records[str(path)])):
        check_physical(records, choices)
        for r in csv.DictReader(ledger):
            d, p, j = r["dataset"], r["policy"], int(r["index"])
            rid = f"{d}-{j:02d}"
            tracefile = f"{d}-{p}.json"
            trace = json.loads(records[f"agent/{r['seed_index']}/{tracefile}"])
            rounds = [rnd for rnd in trace["rounds"] if rnd["cumulative_s"] <= 600]
            check(len(rounds) == int(r["rounds"]) and rounds[-1]["best"] == j == choices["selected"][d][p], rid)
            test = json.loads(records[f"deploy/test/{rid}.json"])
            check(test["checkpoint_sha256"] == hashes[f"deploy/final/{rid}.pt"], rid)
            if d not in candidates:
                candidates[d] = [json.loads(records[f"search/final/{d}-{i:02d}.json"]) for i in range(24)]
                for i, run in enumerate(candidates[d]):
                    check(run["row"] == exposure_search.bank.row(d, i)
                          and run["checkpoint_sha256"] == hashes[f"search/final/{d}-{i:02d}.pt"], d)
            deployed = agent_results.deployment(Path("."), d, j, budget["choices"])
            measured = agent_results.measure(p, trace, 600, candidates[d], deployed)
            check(all(str(value) == r[field] for field, value in measured.items()), (d, p))
            if p == "grid":
                continue
            first = rounds[0]
            ids = first["proposed"]
            if d not in panels:
                runs = [candidates[d][i] for i in sorted(ids)]
                orders = selector([agent_search.prefix(x) for x in runs])
                panels[d] = dict(proposals=ids, validation=[x["validation"][-1] for x in runs],
                                 orders={k: orders[k] for k in ("rp_local", "reversal_split")})
            panel = panels[d]
            check(panel["proposals"] == ids, "First proposals differ")
            if p in ("rp_local", "reversal_split", "qwen", "split_low_reuse", "early"):
                order = [sorted(ids).index(i) for i in first["ranked"]]
                check(panel["orders"].setdefault(p, order) == order, "Ranking drift")
                check(all(o["seen"] == (100 if o["index"] in first["ranked"][:2] else 20)
                          for o in first["observed"]), "Access drift")
    return panels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, default=Path(".artifacts") / TAG, nargs="?")
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    records, hashes = load_archive(args.folder)
    panels = audit(records, hashes)
    first = (json.dumps(panels, indent=2, sort_keys=True) + "\n").encode()
    for name, data in (("choices.json", records["choices.json"]), ("first-round.json", first)):
        path = HERE / name
        if args.export and not path.exists():
            with path.open("xb") as stream:
                stream.write(data)
        check(data == path.read_bytes(), name)
    print(f"Verified choices and first-round panels for {len(panels)} contexts.")


if __name__ == "__main__":
    main()

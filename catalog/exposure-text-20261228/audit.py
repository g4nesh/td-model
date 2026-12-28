"""Run from the project root with PYTHONPATH=. python catalog/exposure-text-20261228/audit.py."""
import json
from pathlib import Path

from scripts import agent_text, exposure_text as et


def previous_splits():
    catalog = json.loads(Path("catalog/agent-text-20261228/sources.json").read_text())
    digests = catalog["overlap_audit"]["previous_split_sha256"].copy()
    for dataset in agent_text.CORPORA:
        m = agent_text.expected_manifest(dataset)
        for split in agent_text.SPLITS:
            name = split + ".txt"
            digests[str(agent_text.DEFAULT_ROOT / dataset / name)] = m["files"][name]["sha256"]
    return digests


def matches(new, previous):
    # Any >=128-byte match includes a whole aligned 64-byte block in the indexed file.
    index = {}
    for path, data in new.items():
        for i in range(0, len(data) - 63, 64):
            index.setdefault(data[i:i+64], []).append((path, i))
    for other in sorted(set(new) | set(previous)):
        right = new[other] if other in new else Path(other).read_bytes()
        if other in previous and et.sha256(right) != previous[other]:
            raise ValueError(f"Previous split differs: {other}")
        for j in range(len(right) - 63):
            for path, i in index.get(right[j:j+64], ()):
                if other in new and path >= other:
                    continue
                left = new[path]
                if i >= 64 and j >= 64 and left[i-64:i] == right[j-64:j]:
                    continue  # An earlier aligned anchor already covers this exact span.
                a, b = i, j
                while a and b and left[a-1] == right[b-1]:
                    a -= 1
                    b -= 1
                n = i + 64 - a
                while a+n < len(left) and b+n < len(right) and left[a+n] == right[b+n]:
                    n += 1
                if n >= 128:
                    yield dict(first=path, first_offset=a, second=other, second_offset=b, length=n)


def inspect():
    previous = previous_splits()
    new, datasets = {}, []
    for dataset in et.CORPORA:
        receipt = et.audit_dataset(dataset)
        manifest = et.expected_manifest(dataset)
        splits = {s: manifest["files"][s + ".txt"] for s in et.SPLITS}
        for split in et.SPLITS:
            path = et.DEFAULT_ROOT / dataset / (split + ".txt")
            new[str(path)] = path.read_bytes()
            if et.sha256(new[str(path)]) != splits[split]["sha256"]:
                raise ValueError(f"New split differs: {path}")
        train = new[str(et.DEFAULT_ROOT / dataset / "train.txt")]
        prefixes = {str(n): et.sha256(train[:n]) for n in et.TRAIN_BYTES}
        datasets.append(dict(dataset=dataset, manifest_sha256=receipt["manifest_sha256"],
                             source=manifest["source"], split_files=splits, prefix_sha256=prefixes))
    return datasets, previous, list(matches(new, previous))


if __name__ == "__main__":
    record = json.loads(Path(__file__).with_name("sources.json").read_text())
    audit = record["overlap_audit"]
    if inspect() != (record["datasets"], audit["previous_split_sha256"], audit["maximal_exact_matches"]):
        raise SystemExit("Corpus or overlap audit differs from sources.json")
    print("Corpus and overlap audit reproduced")

"""Acquire only the pinned public weights and tokenizer. No downloaded code."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import subprocess
import time

MODEL = "Qwen/Qwen3-32B"
REV = "9216db5781bf21249d130ec9da846c4624c16137"


def fetch(url, path):
    # Never log temporary redirect query strings.
    subprocess.run(["curl", "-fsSL", "--retry", "4", "--retry-all-errors",
                    "--connect-timeout", "30", "--max-time", "900", url,
                    "-o", str(path)], check=True, stderr=subprocess.DEVNULL)


def verify(path, ref):
    if path.stat().st_size != ref["size"]:
        raise ValueError(path.name)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if "lfs" in ref:
        if ref["lfs"]["sha256"] != digest:
            raise ValueError(path.name)
    else:
        header = f"blob {path.stat().st_size}".encode() + bytes(1)
        if hashlib.sha1(header + path.read_bytes()).hexdigest() != ref["blobId"]:
            raise ValueError(path.name)
    return digest


def acquire(folder, receipt):
    folder.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    spec = folder/"repo.json"
    fetch(f"https://huggingface.co/api/models/{MODEL}/revision/{REV}?blobs=true", spec)
    repo = json.loads(spec.read_text())
    if repo["sha"] != REV or repo["id"] != MODEL:
        raise ValueError("Wrong model")
    files = {item["rfilename"]: item for item in repo["siblings"]
             if item["rfilename"].endswith((".safetensors", ".json", ".txt", "LICENSE"))}
    if sum(f.endswith(".safetensors") for f in files) != 17:
        raise ValueError("Wrong shard count")

    def download(name):
        if Path(name).name != name:
            raise ValueError("Invalid model filename")
        path = folder/name
        if not path.exists():
            tmp = folder/(name + ".partial")
            fetch(f"https://huggingface.co/{MODEL}/resolve/{REV}/{name}", tmp)
            digest = verify(tmp, files[name])
            tmp.rename(path)
        else:
            digest = verify(path, files[name])
        print("Verified", name, flush=True)
        return name, digest

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        hashes = dict(pool.map(download, files))
    record = dict(model=MODEL, revision=REV, sha256=hashes,
                  bytes=sum(f["size"] for f in files.values()), elapsed_s=time.monotonic()-start)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    with receipt.open("x") as out:
        json.dump(record, out, indent=2, sort_keys=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    acquire(args.folder, args.receipt)

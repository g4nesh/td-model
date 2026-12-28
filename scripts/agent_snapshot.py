"""Transfer only this study via one authenticated Jupyter file download.

On the pod run `python -m scripts.agent_snapshot pack` after writers exit.
The last line gives the unique ZIP path and SHA256. Keep that digest separately.
On the Mac run `python -m scripts.agent_snapshot receive FILE --sha256 DIGEST`.
For upload after receipt, `part FILE --name experiments.tar.zst.part-0000`
streams one verified asset to stdout. The two manifests are in the catalog.
The ZIP is unencrypted. Keep the file private. No command publishes it.
"""
from __future__ import annotations

import argparse
import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import tempfile
from types import SimpleNamespace
import zipfile

from scripts import agent_text, experiment_archive as archive
from scripts.transfer_data import _unique_object

TAG = "agent-2026-12-28"
ROOTS = (Path("runs") / TAG, agent_text.DEFAULT_ROOT)
NAMES = (TAG + ".json", TAG + ".files.json")
PART_SIZE = 256 * 1024**2
RESERVE = 256 * 1024**2
TEXT = {".json", ".jsonl", ".txt", ".log", ".err", ".out", ".sha256"}
SENSITIVE = re.compile(
    rb"""-----begin [^\n]{0,32}private key|(?:proxy|ssh)\.runpod|\.ssh/|https?://[^/\s]{1,180}@"""
    rb"""|github_pat_|gh[pousr]_[a-z0-9]{8}|hf_[a-z0-9]{15}|sk-[a-z0-9_-]{18}|akia[a-z0-9]{16}"""
    rb"""|(?:bearer|basic)\s+[a-z0-9+/_.=-]{12}|x-amz-signature|[?&]signature="""
    rb"""|(?:\btoken|access[_-]?token|hf_token|password|api[_-]?key|client_secret|authorization"""
    rb"""|aws_secret_access_key|cookie|runpod_api_key)["']?\s*[:=]""", re.I)
MEMBER = re.compile(r"archive/(?:data/\d+|data\.pkl|version|byteorder|\.format_version|"
                    r"\.storage_alignment|\.data/serialization_id)")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _safe(name, size):
    path = Path(name)
    check(path.as_posix() == name and path.parent != path and
          any(p in path.parents for p in ROOTS) and
          all(re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_+.-]*", p) for p in path.parts),
          "Invalid study member path")
    check(type(size) is int and size >= 0 and
          (path.suffix in TEXT or path.suffix == ".pt" or (path.suffix == ".lock" and not size)),
          f"Unexpected file type or lock contents: {name}")
    check(not re.search(r"(?:^|/)(?:id_(?:ed25519|rsa)|credentials|secrets?|cookies?)(?:[./]|$)", name, re.I)
          and not SENSITIVE.search(name.encode()), "Sensitive filename")


def _scan_bytes(source, path, numeric=False):
    tail = b""
    while block := source.read(1024**2):
        data = tail + block
        # Tensor storage is mostly binary. Check contiguous printable runs,
        # including separators, without decoding or executing the checkpoint.
        if numeric:
            found = any(SENSITIVE.search(m[0]) for m in re.finditer(rb"[ -~\t\r\n]{6,}", data))
        else:
            found = SENSITIVE.search(data)
        check(not found, f"Possible secret in {path.name}")
        tail = data[-512:]


def _scan(path):
    if path.suffix == ".pt":
        # Read inner records as bytes only. Never unpickle a model on receipt.
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
            check(len(names) == len(set(names)) and "archive/data.pkl" in names, "Invalid checkpoint")
            for item in z.infolist():
                check(MEMBER.fullmatch(item.filename) and item.compress_type == zipfile.ZIP_STORED,
                      f"Unexpected checkpoint member in {path.name}")
                with z.open(item) as stream:
                    _scan_bytes(stream, path, item.filename.startswith("archive/data/"))
    else:
        with path.open("rb") as stream:
            if path.suffix == ".lock":
                fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
            _scan_bytes(stream, path)


def inventory(root, *, scan=True):
    root = root.resolve(strict=True)
    for name in agent_text.CORPORA:
        agent_text.audit_dataset(name, root / ROOTS[1])
    rows = []
    for folder in ROOTS:
        base = archive.destination(root, str(folder))
        check(base.is_dir(), f"Missing {folder}")
        start = len(rows)
        for parent, dirs, files in os.walk(base, onerror=_raise):
            for name in dirs + files:
                path = Path(parent) / name
                check(not path.is_symlink(), "Symlink in input tree")
                if name in dirs:
                    continue
                rel = path.relative_to(root).as_posix()
                info = path.stat()
                check(stat.S_ISREG(info.st_mode), "Non-regular artifact")
                _safe(rel, info.st_size)
                digest = archive.sha(path)
                if scan:
                    _scan(path)
                rows.append(dict(path=rel, bytes=info.st_size, sha256=digest))
        check(len(rows) > start, f"Empty {folder}")
    # The archive orders Path objects by component. A raw string sort puts
    # agent.json before agent/0 even though the directory sorts first.
    return sorted(rows, key=lambda r: Path(r["path"]))


def _raise(error):
    raise error


def _unique_dir(parent):
    check(parent.resolve(strict=True) == parent.absolute() and parent.is_dir(),
          "Expected existing output directory without symlinks")
    return Path(tempfile.mkdtemp(prefix=TAG + "-", dir=parent))


def _stage(root, stage, rows):
    seen = set()
    for row in rows:
        src, dest = root / row["path"], stage / row["path"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        info = src.lstat()
        check(stat.S_ISREG(info.st_mode), "Source changed")
        inode = (info.st_dev, info.st_ino)
        # A repeated inode within a tar would become a forbidden link entry.
        if inode not in seen:
            seen.add(inode)
            try:
                os.link(src, dest, follow_symlinks=False)
                continue
            except OSError as exc:
                if exc.errno not in (errno.EXDEV, errno.EPERM, errno.EOPNOTSUPP):
                    raise
        with src.open("rb") as inp, dest.open("xb") as out:
            shutil.copyfileobj(inp, out)


def _write_new(path, data):
    if path.exists():
        check(path.is_file() and not path.is_symlink() and path.read_bytes() == data,
              f"Existing file differs: {path}")
        return
    with path.open("xb") as out:
        out.write(data)


def pack(root, parent):
    root = root.resolve(strict=True)
    for folder in ROOTS:
        check(not parent.resolve().is_relative_to(root / folder), "Export inside source tree")
    work = _unique_dir(parent)
    print(f"Export directory {work}", file=sys.stderr, flush=True)
    stage, cache, bundle = work / "stage", work / "parts", work / (TAG + ".zip")
    with (work / "pack.log").open("x", buffering=1) as log:
        try:
            print("Checking originals and scanning for secrets", file=log)
            rows = inventory(root)
            print(f"Staging {len(rows)} files", file=log)
            _stage(root, stage, rows)
            print("Packing compressed stream", file=log)
            previous = archive.CHUNK
            try:
                archive.CHUNK = PART_SIZE
                snap = archive.pack(stage, cache, TAG)
            finally:
                archive.CHUNK = previous
            manifest = json.loads((cache / NAMES[1]).read_bytes())
            check(rows == manifest["files"], "Staged contents changed")
            print("Verifying archive and originals", file=log)
            result = archive.restore(stage, cache, snap, manifest)
            check(result["files_created"] == 0 and inventory(root, scan=False) == rows,
                  "Source files changed while packing")
            print("Creating browser bundle", file=log)
            with zipfile.ZipFile(bundle, "x", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
                for name in [*NAMES, *(p["name"] for p in snap["parts"])]:
                    z.write(cache / name, name)
            digest = archive.sha(bundle)
            with zipfile.ZipFile(bundle) as z:
                _metadata(z)
                archive._verified_parts(_ZipCache(z, work), snap)
            receipt = dict(bundle=str(bundle), bytes=bundle.stat().st_size, sha256=digest,
                           files=len(rows), checkpoints=sum(r["path"].endswith(".pt") for r in rows),
                           archive_sha256=snap["archive_sha256"], uncompressed_bytes=manifest["total_bytes"])
            _write_new(work / "export.json", (json.dumps(receipt, indent=2) + "\n").encode())
            print("Export verified", file=log)
            return receipt
        except Exception as exc:
            print(f"Failed during export ({type(exc).__name__}). Retry in a fresh directory.", file=log)
            raise


class _ZipCache:
    """Present a read-only ZIP as the part files expected by experiment_archive."""

    def __init__(self, z, work):
        self.z, self.work = z, work

    def __truediv__(self, name):
        if name == "restore-receipt.json":
            return self.work / name
        info = self.z.getinfo(name)
        return SimpleNamespace(name=name, stat=lambda: SimpleNamespace(st_size=info.file_size),
                               open=lambda mode: self.z.open(info, "r"))


def _metadata(z):
    names = z.namelist()
    check(len(names) == len(set(names)) and set(NAMES) <= set(names), "Duplicate or missing manifests")
    for info in z.infolist():
        check(info.compress_type == zipfile.ZIP_STORED and not info.flag_bits & 1
              and not stat.S_ISLNK(info.external_attr >> 16), "Invalid ZIP member")
    check(all(z.getinfo(n).file_size <= 32 * 1024**2 for n in NAMES), "Oversized manifest")
    raw = {n: z.read(n) for n in NAMES}
    snap, manifest = [json.loads(raw[n], object_pairs_hook=_unique_object) for n in NAMES]
    check(snap["tag"] == TAG and snap["repository"] == archive.REPO and
          snap["release_url"] == f"https://github.com/{archive.REPO}/releases/tag/{TAG}" and
          snap["schema_version"] == manifest["schema_version"] == 1 and
          snap["files_manifest"] == NAMES[1] and snap["contents"] == ["data", "runs"] and
          hashlib.sha256(raw[NAMES[1]]).hexdigest() == snap["files_manifest_sha256"], "Wrong snapshot")
    parts = snap["parts"]
    check(parts and len(names) == len(parts) + 2, "Extra or missing ZIP member")
    for i, p in enumerate(parts):
        name = f"experiments.tar.zst.part-{i:04d}"
        check(p["name"] == name and name in names and
              0 < p["bytes"] == z.getinfo(name).file_size <= PART_SIZE, "Invalid archive part")
    check(sum(p["bytes"] for p in parts) == snap["archive_bytes"], "Incorrect archive size")
    rows = manifest["files"]
    for r in rows:
        _safe(r["path"], r["bytes"])
    check(len({r["path"].casefold() for r in rows}) == len(rows) == manifest["file_count"] ==
          snap["file_count"] and sum(r["bytes"] for r in rows) == manifest["total_bytes"] ==
          snap["uncompressed_bytes"] and all(any(Path(r["path"]).is_relative_to(p)
          for r in rows) for p in ROOTS), "Invalid inventory")
    return raw, snap, manifest


def _index(root, raw):
    base = root / "catalog/artifact_snapshots"
    check(base.resolve() == base, "Symlink in snapshot catalog path")
    for name in NAMES:
        path = base / name
        check(not path.is_symlink() and (not path.exists() or
              (path.is_file() and path.read_bytes() == raw[name])), f"Catalog conflict: {name}")
    return base


def receive(root, bundle, sha256):
    root = root.resolve(strict=True)
    check(not bundle.is_symlink() and bundle.is_file() and archive.sha(bundle) == sha256,
          "Bundle SHA256 mismatch")
    with zipfile.ZipFile(bundle) as z:
        raw, snap, manifest = _metadata(z)
        index = _index(root, raw)
        required = 0
        for row in manifest["files"]:
            path = archive.destination(root, row["path"])
            if not path.exists():
                required += row["bytes"] + 4096
        required += max(r["bytes"] for r in manifest["files"]) + RESERVE
        check(shutil.disk_usage(root).free >= required, f"Need {required:,} free bytes to receive bundle")
        parent = root / ".artifacts"
        check(not parent.is_symlink(), "Symlink cache root")
        parent.mkdir(exist_ok=True)
        work = _unique_dir(parent)
        result = archive.restore(root, _ZipCache(z, work), snap, manifest)
        check(inventory(root) == manifest["files"], "Restored tree differs from original")
        index.mkdir(parents=True, exist_ok=True)
        for name in NAMES:
            _write_new(index / name, raw[name])
        return dict(result, bundle_sha256=sha256, receipt=str(work / "restore-receipt.json"))


def stream_part(root, bundle, name, out):
    """Stream an upload part only after verifying it against the received catalog."""
    root = root.resolve(strict=True)
    check(not bundle.is_symlink() and bundle.is_file(), "Unsafe bundle")
    with zipfile.ZipFile(bundle) as z:
        raw, snap, _ = _metadata(z)
        index = _index(root, raw)
        check(all((index / n).is_file() for n in NAMES), "Receive this bundle first")
        parts = {p["name"]: p for p in snap["parts"]}
        check(name in parts, "Unknown part")
        with z.open(name) as source:
            check(hashlib.file_digest(source, "sha256").hexdigest() == parts[name]["sha256"],
                  "Corrupt upload part")
        with z.open(name) as source:
            shutil.copyfileobj(source, out, 1024**2)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("scan")
    export = commands.add_parser("pack")
    export.add_argument("--output-parent", type=Path, default=Path("/workspace"))
    for cmd, option in (("receive", "--sha256"), ("part", "--name")):
        sub = commands.add_parser(cmd)
        sub.add_argument("bundle", type=Path)
        sub.add_argument(option, required=True)
    args = parser.parse_args(argv)
    root = Path.cwd()
    if args.command == "scan":
        result = dict(files=len(inventory(root)))
    elif args.command == "pack":
        result = pack(root, args.output_parent)
    elif args.command == "receive":
        result = receive(root, args.bundle, args.sha256)
    else:
        return stream_part(root, args.bundle, args.name, sys.stdout.buffer)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()

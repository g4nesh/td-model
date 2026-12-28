"""Export the stopped exposure batch as individual private release assets.

On the pod, from the project root, run
    python -m scripts.exposure_snapshot pack --output-parent /workspace
Use --jupyter-root / if the file browser is rooted at /. Retain the printed
snapshot SHA256 separately. Download the two manifests and the numbered
parts listed in index.html into a single private directory.

On the Mac, check a download without making a second copy
    python -m scripts.exposure_snapshot verify DIR --sha256 DIGEST --catalog
For a full restore use receive DIR --sha256 DIGEST instead. The directory is
ready for experiment_archive.py publish after verification. No command here
uploads, deletes original files or publishes credentials.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import html
import io
import json
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import tarfile
import tempfile
from urllib.parse import quote

from scripts import agent_snapshot as transfer, experiment_archive as archive, exposure_text
from scripts.agent_snapshot import check
from scripts.transfer_data import _unique_object

TAG = "exposure-2026-12-28"
ROOTS = (Path("runs") / TAG, exposure_text.DEFAULT_ROOT)
NAMES = (TAG + ".json", TAG + ".files.json")
PART_SIZE = 1_600_000_000


def _safe(name, size):
    path = Path(name)
    check(path.as_posix() == name and any(p in path.parents for p in ROOTS)
          and all(re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_+.-]*", p) for p in path.parts),
          "Invalid exposure member path")
    report = path.parent == ROOTS[0] / "report" and path.name in (
        "README.md", "decisions.csv", "metrics.csv")
    check(type(size) is int and size >= 0 and
          (report or path.suffix in transfer.TEXT or path.suffix == ".pt" or
           (path.suffix == ".lock" and size == 0)), "Unexpected file type or lock contents")
    check(not re.search(r"(?:^|/)(?:id_(?:ed25519|rsa)|credentials|secrets?|cookies?)(?:[./]|$)",
                        name, re.I) and not transfer.SENSITIVE.search(name.encode()),
          "Sensitive filename")


def inventory(root, *, scan=True):
    root = root.resolve(strict=True)
    rows, checkpoints = [], []
    for folder in ROOTS:
        base = archive.destination(root, str(folder))
        check(base.is_dir(), f"Missing {folder}")
        start = len(rows)
        for parent, dirs, files in os.walk(base, onerror=transfer._raise):
            for name in dirs + files:
                path = Path(parent) / name
                check(not path.is_symlink(), "Symlink in input tree")
                if name in dirs:
                    continue
                info = path.stat()
                check(stat.S_ISREG(info.st_mode), "Non-regular artifact")
                rel = path.relative_to(root).as_posix()
                _safe(rel, info.st_size)
                rows.append(dict(path=rel, bytes=info.st_size, sha256=archive.sha(path)))
                if scan:
                    if path.suffix == ".pt":
                        checkpoints.append(path)
                    else:
                        transfer._scan(path)
        check(len(rows) > start, f"Empty {folder}")
    for book in exposure_text.CORPORA:
        exposure_text.audit_dataset(book, root / ROOTS[1])
    # Byte scanning does not unpickle any checkpoint. Parallelize only large exports.
    if len(checkpoints) >= 64:
        with ProcessPoolExecutor(max_workers=min(os.cpu_count() or 1, 4)) as pool:
            list(pool.map(transfer._scan, checkpoints))
    else:
        for path in checkpoints:
            transfer._scan(path)
    return sorted(rows, key=lambda r: Path(r["path"]))


def _metadata(directory, digest):
    check(directory.is_dir() and not directory.is_symlink(), "Unsafe export directory")
    raw = {}
    for name in NAMES:
        file = directory / name
        check(not file.is_symlink() and file.is_file() and file.stat().st_size <= 32 * 1024**2,
              f"Missing or invalid manifest {name}")
        raw[name] = file.read_bytes()
    check(hashlib.sha256(raw[NAMES[0]]).hexdigest() == digest, "Snapshot SHA256 mismatch")
    snap = json.loads(raw[NAMES[0]], object_pairs_hook=_unique_object)
    check(hashlib.sha256(raw[NAMES[1]]).hexdigest() == snap["files_manifest_sha256"],
          "Files manifest SHA256 mismatch")
    manifest = json.loads(raw[NAMES[1]], object_pairs_hook=_unique_object)
    check(snap["tag"] == TAG and snap["repository"] == archive.REPO and
          snap["release_url"] == f"https://github.com/{archive.REPO}/releases/tag/{TAG}" and
          snap["schema_version"] == manifest["schema_version"] == 1 and
          snap["files_manifest"] == NAMES[1] and snap["contents"] == ["data", "runs"],
          "Wrong snapshot or file manifest")
    parts = snap["parts"]
    check(parts and sum(p["bytes"] for p in parts) == snap["archive_bytes"], "Incorrect archive size")
    for i, part in enumerate(parts):
        check(part["name"] == f"experiments.tar.zst.part-{i:04d}" and
              0 < part["bytes"] <= PART_SIZE, "Invalid part name or size")
        path = directory / part["name"]
        check(not path.is_symlink() and path.is_file(), f"Missing or unsafe part {path.name}")
    rows = manifest["files"]
    for row in rows:
        _safe(row["path"], row["bytes"])
    check(len({r["path"].casefold() for r in rows}) == len(rows) == manifest["file_count"] ==
          snap["file_count"] and sum(r["bytes"] for r in rows) == manifest["total_bytes"] ==
          snap["uncompressed_bytes"] and all(any(Path(r["path"]).is_relative_to(p)
          for r in rows) for p in ROOTS), "Invalid inventory")
    return raw, snap, manifest


def _verify_stream(directory, snap, manifest):
    """Check each compressed part, their concatenation and each tar entry in place."""
    import zstandard

    paths = archive._verified_parts(directory, snap)
    with io.BufferedReader(archive._PartStream(paths)) as raw, \
            zstandard.ZstdDecompressor().stream_reader(raw) as reader, \
            tarfile.open(fileobj=reader, mode="r|") as tar:
        for member, row in zip(tar, manifest["files"], strict=True):
            check(member.isfile() and member.name == row["path"] and member.size == row["bytes"],
                  "Unexpected archive entry")
            with tar.extractfile(member) as stream:
                check(hashlib.file_digest(stream, "sha256").hexdigest() == row["sha256"],
                      f"Member SHA256 mismatch {member.name}")


def pack(root, parent, jupyter_root=None):
    root = root.resolve(strict=True)
    parent = parent.resolve(strict=True)
    base = (jupyter_root or parent).resolve(strict=True)
    check(parent.is_relative_to(base), "Output must be within the Jupyter server root")
    for folder in ROOTS:
        src = archive.destination(root, str(folder))
        check(not parent.is_relative_to(src), "Export inside source tree")
        check(parent.stat().st_dev == src.stat().st_dev, "Use the same filesystem for hardlink staging")
    directory = Path(tempfile.mkdtemp(prefix=TAG + "-", dir=parent))
    print(f"Export directory {directory}", file=sys.stderr, flush=True)
    rows = inventory(root)
    print(f"Packing {len(rows)} files", file=sys.stderr, flush=True)
    # Stage only the requested subtrees. Pack straight to bounded release
    # pieces, then remove the temporary hardlinks. No ZIP or assembled tar.
    with tempfile.TemporaryDirectory(prefix=".exposure-stage-", dir=parent) as tmp:
        stage = Path(tmp)
        transfer._stage(root, stage, rows)
        old = archive.CHUNK
        try:
            archive.CHUNK = PART_SIZE
            archive.pack(stage, directory, TAG)
        finally:
            archive.CHUNK = old
    digest = archive.sha(directory / NAMES[0])
    raw, snap, manifest = _metadata(directory, digest)
    check(manifest["files"] == rows, "Staged files changed")
    _verify_stream(directory, snap, manifest)
    check(inventory(root, scan=False) == rows, "Source changed during export")
    assets = [dict(name=n, bytes=len(raw[n]), sha256=hashlib.sha256(raw[n]).hexdigest())
              for n in NAMES] + snap["parts"]
    for asset in assets:
        relative = (directory / asset["name"]).relative_to(base).as_posix()
        asset["url"] = "/files/" + quote(relative) + "?download=1"
    links = [f'<li><a download href="{html.escape(a["url"])}">{a["name"]}</a> '
             f'({a["bytes"]:,} bytes) <code>{a["sha256"]}</code></li>' for a in assets]
    page = ('<!doctype html><meta charset="utf-8"><title>Exposure archive</title>'
            '<h1>Private exposure archive</h1><p>Download every file into the same folder.</p>'
            '<ol>' + ''.join(links) + '</ol>')
    transfer._write_new(directory / "index.html", page.encode())
    result = dict(directory=str(directory), sha256=digest, archive_sha256=snap["archive_sha256"],
                  archive_bytes=snap["archive_bytes"], uncompressed_bytes=manifest["total_bytes"],
                  files=len(rows), checkpoints=sum(r["path"].endswith(".pt") for r in rows),
                  index="/files/" + quote((directory / "index.html").relative_to(base).as_posix()),
                  assets=assets)
    transfer._write_new(directory / "export.json", (json.dumps(result, indent=2) + "\n").encode())
    return result


def verify(root, directory, sha256, *, catalog=False, restore=False):
    root = root.resolve(strict=True)
    raw, snap, manifest = _metadata(directory, sha256)
    index = root / "catalog/artifact_snapshots"
    if catalog or restore:
        check(index.resolve() == index, "Symlink in catalog path")
        for name in NAMES:
            path = index / name
            check(not path.is_symlink() and (not path.exists() or
                  (path.is_file() and path.read_bytes() == raw[name])), f"Catalog conflict {name}")
    if restore:
        rows = manifest["files"]
        needed = sum(r["bytes"] + 4096 for r in rows if
                     not archive.destination(root, r["path"]).exists())
        needed += max(r["bytes"] for r in rows) + transfer.RESERVE
        check(shutil.disk_usage(root).free >= needed, f"Need {needed:,} free bytes for restore")
        check(not (directory / "restore-receipt.json").is_symlink(), "Unsafe receipt")
        result = archive.restore(root, directory, snap, manifest)
        check(inventory(root) == rows, "Restored tree differs from original")
    else:
        _verify_stream(directory, snap, manifest)
        result = dict(status="verified_in_place", files_verified=snap["file_count"],
                      files_created=0, bytes=manifest["total_bytes"])
    if catalog or restore:
        index.mkdir(parents=True, exist_ok=True)
        for name in NAMES:
            transfer._write_new(index / name, raw[name])
    return dict(result, snapshot_sha256=sha256, archive_bytes=snap["archive_bytes"],
                parts=len(snap["parts"]), catalog=catalog or restore)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("scan")
    export = commands.add_parser("pack")
    export.add_argument("--output-parent", type=Path, default=Path("/workspace"))
    export.add_argument("--jupyter-root", type=Path)
    for name in ("verify", "receive"):
        sub = commands.add_parser(name)
        sub.add_argument("directory", type=Path)
        sub.add_argument("--sha256", required=True)
        if name == "verify":
            sub.add_argument("--catalog", action="store_true")
    args = parser.parse_args(argv)
    root = Path.cwd()
    if args.command == "scan":
        rows = inventory(root)
        result = dict(files=len(rows), bytes=sum(r["bytes"] for r in rows))
    elif args.command == "pack":
        result = pack(root, args.output_parent, args.jupyter_root)
    else:
        result = verify(root, args.directory, args.sha256, catalog=getattr(args, "catalog", False),
                        restore=args.command == "receive")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()

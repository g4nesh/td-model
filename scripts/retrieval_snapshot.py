"""Transfer the retrieval study one zstd frame at a time, without a second full archive.

On the stopped queue, from the study root:
  python -m scripts.retrieval_snapshot plan
  python -m scripts.retrieval_snapshot emit 0
Download retrieval-export/retrieval-plan.json and each generated part. The plan
prints a SHA256 to copy independently of the downloads. Before reclaiming any
pod-side staging space, verify the matching downloaded part on the destination:
  python -m scripts.retrieval_snapshot verify 0 --directory DIR --pin SHA
After all parts arrive, verify every member and write experiment_archive's
private release pointers in the local checkout (no publication or extraction):
  python -m scripts.retrieval_snapshot ingest --directory DIR --pin SHA --tag TAG
The download directory is the release staging directory. Keep original names.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile
import tempfile

from scripts import experiment_archive as archive


RUN = Path("runs/retrieval-2026-12-29")
DATA = Path("data/retrieval-text-20261229")
STUDIES = ("pair0", "pair1", "pair2", "scale", "main")
PILOTS = ("pilot-graph-320", "pilot-graph-512")
RECEIPTS = ("weights.json", "preflight-tests.log", "corpus.log", "study-tests.log", "queue.log")
PLAN = "retrieval-plan.json"
FRAME = 1_500_000_000
LIMIT = 1_550_000_000
BLOCK = 4 * 1024 * 1024
SCHEMA = "td-retrieval-transfer-v1"


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _allowed(name):
    """Check the same path policy at collection and import."""
    p = Path(name)
    _check(name == p.as_posix() and not p.is_absolute() and "\\" not in name, "Unsafe name")
    for part in p.parts:
        _check(not part.startswith((".", "id_ed25519", "id_rsa")) and
               part not in {"weights", "cache", "__pycache__", "venv", "q32", "node_modules"}
               and not part.endswith((".pem", ".key", ".pyc", ".safetensors")), f"Unsafe path: {name}")
    if DATA in p.parents:
        return
    _check(RUN in p.parents, "Foreign artifact")
    rel = p.relative_to(RUN)
    if rel.parts[0] == "pod" and len(rel.parts) > 1:
        src = rel.relative_to("pod")
        ok = (src.parts[0] in PILOTS and len(src.parts) > 1 or
              len(src.parts) == 1 and (src.name in RECEIPTS or src.match("pilot-graph-*.log")))
    else:
        ok = (rel.parts[0] in STUDIES and len(rel.parts) > 1 or
              len(rel.parts) == 1 and (rel.name == "queue.lock" or rel.match("gpu-*.csv")))
    _check(ok, f"Outside retrieval scope: {name}")


def _inventory(root):
    root = root.resolve()
    paths, missing = {}, []
    for directory in (DATA, *(RUN/n for n in STUDIES), *map(Path, PILOTS)):
        pilot = directory.name in PILOTS
        folder = root/directory if pilot else archive.destination(root, str(directory))
        _check(not folder.is_symlink(), f"Linked folder: {directory}")
        if not folder.exists():
            missing.append(str(directory))
            continue
        _check(folder.is_dir(), f"Not a directory: {directory}")
        for f in folder.rglob("*"):
            _check(not f.is_symlink(), f"Linked artifact: {f}")
            if not f.is_dir():
                paths[f] = str(RUN/"pod"/f.relative_to(root) if pilot else f.relative_to(root))
    for name in RECEIPTS:
        if (root/name).exists() or (root/name).is_symlink():
            paths[root/name] = str(RUN/"pod"/name)
        else:
            missing.append(name)
    for folder, pattern, prefix in ((root, "pilot-graph-*.log", RUN/"pod"),
                                    (root/RUN, "gpu-*.csv", RUN), (root/RUN, "queue.lock", RUN)):
        files = list(folder.glob(pattern))
        if not files:
            missing.append(str(folder.relative_to(root)/pattern))
        for f in files:
            paths[f] = str(prefix/f.name)
    result = []
    for f, name in sorted(paths.items(), key=lambda item: item[1]):
        _allowed(name)
        _check(not f.is_symlink() and f.is_file(), f"Not a regular file: {name}")
        s = f.stat()
        result.append((name, s.st_size, f, s.st_dev, s.st_ino, s.st_mtime_ns, s.st_ctime_ns))
    return result, missing


@contextmanager
def _idle(root):
    lock = archive.destination(root, str(RUN/"queue.lock"))
    with lock.open("rb") as stream:
        fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
        yield


@contextmanager
def _create(path):
    """Expose a new file atomically only after all checks pass."""
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".retrieval-") as stream:
        yield stream
        stream.flush()
        os.fsync(stream.fileno())
        os.link(stream.name, path)


def _layout(items):
    """Regular files only, including separate contents for each hard-linked path."""
    layout, offset = [], 0
    for name, size, path, *_ in items:
        h = tarfile.TarInfo(name)
        h.size, h.mode = size, 0o600
        header = h.tobuf(format=tarfile.PAX_FORMAT)
        layout.append((offset, header, name, path, size))
        offset += len(header) + size + (-size % 512)
    return layout, offset + 1024  # two end-of-archive blocks


class _Sink:
    def __init__(self, combined=None, file=None):
        self.digest, self.combined, self.file = hashlib.sha256(), combined, file
        self.size = 0

    def write(self, data):
        self.digest.update(data)
        if self.combined is not None:
            self.combined.update(data)
        if self.file is not None:
            self.file.write(data)
        self.size += len(data)
        return len(data)


def _frame(layout, total, index, span, sink, hashes=None):
    """Reproduce just one range of a tar, even if a single file spans many frames."""
    import zstandard
    start, end = index*span, min((index+1)*span, total)
    compressor = zstandard.ZstdCompressor(level=3, write_checksum=True)
    with compressor.stream_writer(sink, size=end-start, closefd=False) as out:
        def portion(base, block):
            lo, hi = max(0, start-base), min(len(block), end-base)
            if lo < hi:
                out.write(block[lo:hi])

        for offset, header, name, path, size in layout:
            if offset >= end:
                break
            first = offset + len(header)
            if first + size + (-size % 512) <= start:
                continue
            portion(offset, header)
            lo, hi = max(start-first, 0), min(size, end-first)
            if lo < hi:
                with path.open("rb") as stream:
                    stream.seek(lo)
                    while lo < hi:
                        block = stream.read(min(BLOCK, hi-lo))
                        _check(block, f"Short read: {name}")
                        if hashes is not None:
                            hashes[name].update(block)
                        out.write(block)
                        lo += len(block)
            portion(first+size, bytes(-size % 512))
        portion(total-1024, bytes(1024))
    _check(0 < sink.size <= LIMIT, "Output part too large")
    return dict(name=f"experiments.tar.zst.part-{index:04d}", bytes=sink.size,
                sha256=sink.digest.hexdigest())


def plan(root, output, span=FRAME):
    """Single source pass, no archive storage. The printed pin binds all file and part hashes."""
    import zstandard
    _check(0 < span <= FRAME, "Invalid frame length")
    with _idle(root), _create(output/PLAN) as stream:
        items, missing = _inventory(root)
        layout, total = _layout(items)
        hashes = {name: hashlib.sha256() for name, *_ in items}
        combined = hashlib.sha256()
        parts = [_frame(layout, total, i, span, _Sink(combined), hashes)
                 for i in range((total+span-1)//span)]
        _check((items, missing) == _inventory(root), "Source changed during inventory")
        rows = [dict(path=name, bytes=size, sha256=hashes[name].hexdigest()) for name, size, *_ in items]
        manifest = dict(schema_version=1, created_at_utc=datetime.now(timezone.utc).isoformat(),
                        file_count=len(rows), total_bytes=sum(r["bytes"] for r in rows), files=rows,
                        missing_inputs=missing)
        value = dict(schema=SCHEMA, manifest=manifest, frame_bytes=span, tar_bytes=total, parts=parts,
                     zstd=list(zstandard.ZSTD_VERSION), archive_bytes=sum(p["bytes"] for p in parts),
                     archive_sha256=combined.hexdigest())
        stream.write(json.dumps(value, sort_keys=True, indent=2).encode()+b"\n")
    return dict(pin=archive.sha(output/PLAN), parts=len(parts), files=len(rows),
                missing=missing, archive_bytes=value["archive_bytes"])


def _read(output, pin):
    path = output/PLAN
    _check(not path.is_symlink(), "Linked plan")
    raw = path.read_bytes()
    _check(pin == hashlib.sha256(raw).hexdigest(), "Transfer pin mismatch")
    value = json.loads(raw)
    _check(value["schema"] == SCHEMA and 0 < value["frame_bytes"] <= FRAME, "Invalid plan")
    manifest = value["manifest"]
    rows = manifest["files"]
    for r in rows:
        _allowed(r["path"])
    _check(len({r["path"] for r in rows}) == len(rows) == manifest["file_count"]
           and sum(r["bytes"] for r in rows) == manifest["total_bytes"], "Invalid file manifest")
    for i, part in enumerate(value["parts"]):
        _check(part["name"] == f"experiments.tar.zst.part-{i:04d}" and 0 < part["bytes"] <= LIMIT,
               "Invalid archive part")
    _check(sum(p["bytes"] for p in value["parts"]) == value["archive_bytes"], "Archive size drift")
    return value


def _part(value, i):
    _check(0 <= i < len(value["parts"]), "Unknown part")
    return value["parts"][i]


def verify(output, pin, index):
    part = _part(_read(output, pin), index)
    path = output/part["name"]
    _check(not path.is_symlink() and path.stat().st_size == part["bytes"]
           and archive.sha(path) == part["sha256"], "Downloaded part differs")
    return part


def emit(root, output, index, pin=None):
    value = _read(output, pin or archive.sha(output/PLAN))
    part = _part(value, index)
    with _idle(root), _create(output/part["name"]) as stream:
        items, missing = _inventory(root)
        expected = [(row["path"], row["bytes"]) for row in value["manifest"]["files"]]
        _check([(name, size) for name, size, *_ in items] == expected
               and missing == value["manifest"]["missing_inputs"], "Source inventory changed")
        layout, total = _layout(items)
        actual = _frame(layout, total, index, value["frame_bytes"], _Sink(file=stream))
        _check(actual == part, "Part differs from plan. Check the originals and zstd version")
    return part


def ingest(root, output, pin, tag):
    """Check the entire compressed stream and every member before writing any pointers."""
    import zstandard
    archive.valid_tag(tag)
    value = _read(output, pin)
    for d in (root/"catalog"/"artifact_snapshots", output):
        for name in (f"{tag}.json", f"{tag}.files.json"):
            if (d/name).exists() or (d/name).is_symlink():
                raise FileExistsError(d/name)
    _check(all(not (output/p["name"]).is_symlink() for p in value["parts"]), "Linked archive part")
    paths = archive._verified_parts(output, value)
    manifest = value["manifest"]
    with io.BufferedReader(archive._PartStream(paths)) as raw, \
            zstandard.ZstdDecompressor().stream_reader(raw, read_across_frames=True) as data, \
            tarfile.open(fileobj=data, mode="r|") as tar:
        for member, row in zip(tar, manifest["files"], strict=True):
            _check(member.isfile() and member.name == row["path"] and member.size == row["bytes"],
                   "Unexpected archive member")
            digest = hashlib.sha256()
            with tar.extractfile(member) as source:
                for chunk in iter(lambda: source.read(BLOCK), b""):
                    digest.update(chunk)
            _check(digest.hexdigest() == row["sha256"], f"File hash mismatch: {member.name}")
    return archive._write_snapshot(root, output, manifest, tag, value["parts"],
                                   value["archive_bytes"], value["archive_sha256"])


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    for key in ("plan", "emit", "verify", "ingest"):
        p = sub.add_parser(key)
        p.add_argument("--directory", type=Path, default=Path("retrieval-export"))
        if key != "plan":
            p.add_argument("--pin", required=key != "emit")
        if key in ("emit", "verify"):
            p.add_argument("indices", type=int, nargs="+")
        if key == "ingest":
            p.add_argument("--tag", required=True)
    args = cli.parse_args(argv)
    root, output = Path.cwd(), args.directory.resolve()
    if args.command == "plan":
        result = plan(root, output)
    elif args.command == "ingest":
        result = ingest(root, output, args.pin, args.tag)
        result = dict(tag=result["tag"], files=result["file_count"], parts=len(result["parts"]))
    else:
        for i in args.indices:
            result = (emit(root, output, i, args.pin) if args.command == "emit"
                      else verify(output, args.pin, i))
            print(json.dumps(result), flush=True)
        return
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

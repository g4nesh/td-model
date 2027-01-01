#!/usr/bin/env python3
"""Preserve data/ and runs/ in checksummed private GitHub artifact snapshots."""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tarfile
import tempfile

REPO = "g4nesh/td-model"
PRIVATE_STORE = "g4nesh/td-model-artifacts"
CHUNK = 16 * 1024 * 1024
ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def valid_tag(tag):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,100}", tag):
        raise ValueError("Use a plain release tag without slashes or whitespace")
    return tag


def destination(root, name):
    root = root.resolve()
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts or not p.parts or p.parts[0] not in ("data", "runs"):
        raise ValueError(f"Unsafe artifact path: {name}")
    result = root.joinpath(*p.parts)
    current = root
    for part in p.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"Symlink in artifact destination: {name}")
    if not result.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Artifact escapes destination: {name}")
    return result


def inventory(root):
    rows = []
    for folder in ("data", "runs"):
        for p in sorted((root / folder).rglob("*")):
            relative = str(p.relative_to(root))
            destination(root, relative)
            if p.is_file():
                if any(part.startswith(".env") or part == ".ssh" for part in p.parts) or p.name.startswith("id_ed25519"):
                    raise ValueError(f"Credential-like path inside artifact roots: {relative}")
                rows.append({"path": relative, "bytes": p.stat().st_size, "sha256": sha(p)})
    return {"schema_version": 1, "created_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "file_count": len(rows), "total_bytes": sum(x["bytes"] for x in rows), "files": rows}


def _write_snapshot(root, output, manifest, tag, parts, archive_bytes, archive_sha256, repository=REPO):
    valid_tag(tag)
    index = root / "catalog" / "artifact_snapshots"
    files_name = f"{tag}.files.json"
    if (index / f"{tag}.json").exists():
        raise FileExistsError("Snapshot tags are immutable; choose a new tag")
    write_json(output / files_name, manifest)
    snapshot = {"schema_version": 1, "tag": tag, "repository": repository,
                "release_url": f"https://github.com/{repository}/releases/tag/{tag}",
                "file_count": manifest["file_count"], "uncompressed_bytes": manifest["total_bytes"],
                "archive_bytes": archive_bytes, "archive_sha256": archive_sha256,
                "files_manifest": files_name, "files_manifest_sha256": sha(output / files_name),
                "parts": parts, "contents": ["data", "runs"],
                "publication_status": "prepared; verify release before claiming it is uploaded"}
    write_json(output / f"{tag}.json", snapshot)
    write_json(index / files_name, manifest)
    write_json(index / f"{tag}.json", snapshot)
    return snapshot


class _PartWriter(io.RawIOBase):
    """Write one compressed stream as bounded parts without a duplicate archive."""

    def __init__(self, output):
        super().__init__()
        self.output = output
        self.buffer = bytearray()
        self.parts = []
        self.digest = hashlib.sha256()
        self.total_bytes = 0
        self.failed = False

    def writable(self):
        return True

    def _emit(self):
        if not self.buffer:
            return
        name = f"experiments.tar.zst.part-{len(self.parts):04d}"
        try:
            with (self.output / name).open("xb") as stream:
                stream.write(self.buffer)
        except BaseException:
            self.failed = True
            raise
        self.parts.append({"name": name, "bytes": len(self.buffer),
                           "sha256": hashlib.sha256(self.buffer).hexdigest()})
        self.buffer.clear()

    def write(self, data):
        if self.closed:
            raise ValueError("Write to a closed part stream")
        if self.failed:
            raise ValueError("Write to a failed part stream")
        view = memoryview(data).cast("B")
        self.digest.update(view)
        self.total_bytes += len(view)
        offset = 0
        while offset < len(view):
            size = min(CHUNK - len(self.buffer), len(view) - offset)
            self.buffer.extend(view[offset:offset + size])
            offset += size
            if len(self.buffer) == CHUNK:
                self._emit()
        return len(view)

    def close(self):
        try:
            if not self.closed and not self.failed:
                self._emit()
        finally:
            super().close()


def finalize(root, output, manifest, tag):
    """Support legacy callers that already produced a stable assembled archive."""
    valid_tag(tag)
    if (root / "catalog" / "artifact_snapshots" / f"{tag}.json").exists():
        raise FileExistsError("Snapshot tags are immutable; choose a new tag")
    archive = output / "experiments.tar.zst"
    with _PartWriter(output) as parts:
        with archive.open("rb") as stream:
            for block in iter(lambda: stream.read(CHUNK), b""):
                parts.write(block)
    return _write_snapshot(root, output, manifest, tag, parts.parts,
                           parts.total_bytes, parts.digest.hexdigest())


def pack(root, output, tag, *, repository=REPO):
    import zstandard
    valid_tag(tag)
    if (root / "catalog" / "artifact_snapshots" / f"{tag}.json").exists():
        raise FileExistsError("Snapshot tags are immutable; choose a new tag")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    manifest = inventory(root)
    with _PartWriter(output) as parts:
        with zstandard.ZstdCompressor(level=6, threads=4).stream_writer(parts, closefd=False) as compressed:
            with tarfile.open(fileobj=compressed, mode="w|") as archive:
                for row in manifest["files"]:
                    archive.add(root / row["path"], arcname=row["path"], recursive=False)
    # Include additions and removals, not just modifications to the original files.
    if inventory(root)["files"] != manifest["files"]:
        raise RuntimeError("Artifacts changed during packing; use a fresh output and retry")
    return _write_snapshot(root, output, manifest, tag, parts.parts,
                           parts.total_bytes, parts.digest.hexdigest(), repository)


def gh(*args):
    proc = subprocess.run(["gh", *args], capture_output=True, text=True)
    if proc.returncode:
        raise RuntimeError(proc.stderr.strip() or "GitHub CLI command failed")
    return proc.stdout


def private_target(repo):
    """Never infer artifact visibility from the source checkout."""
    if repo not in (REPO, PRIVATE_STORE):
        raise ValueError("Unexpected artifact repository")
    meta = json.loads(gh("repo", "view", repo, "--json", "nameWithOwner,isPrivate,defaultBranchRef"))
    if meta["nameWithOwner"] != repo or meta["isPrivate"] is not True:
        raise ValueError("Refusing to upload experiment data to a non-private repository")
    return meta["defaultBranchRef"]["name"]


def publish(output, tag):
    valid_tag(tag)
    snapshot = json.loads((output / f"{tag}.json").read_text())
    repo = snapshot["repository"]
    branch = private_target(repo)
    check = subprocess.run(["gh", "release", "view", tag, "--repo", repo, "--json", "apiUrl,isDraft"], capture_output=True, text=True)
    if check.returncode:
        notes = output / "release-notes.md"
        source = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        notes.write_text(f"Experiment snapshot of {snapshot['file_count']} files "
                         f"({snapshot['uncompressed_bytes']:,} uncompressed bytes).\n\n"
                         f"Source commit [`{source[:10]}`](https://github.com/{REPO}/commit/{source}). "
                         "The file manifest lists the exact contents. Restore from the source checkout "
                         f"with `python -m scripts.experiment_archive restore --tag {tag}`.\n")
        target = source if repo == REPO else branch
        gh("release", "create", tag, "--repo", repo, "--target", target, "--draft", "--title", tag, "--notes-file", str(notes))
        view = json.loads(gh("release", "view", tag, "--repo", repo, "--json", "apiUrl,isDraft"))
    else:
        view = json.loads(check.stdout)
    # GitHub's by-tag endpoint does not find unpublished draft releases.
    release = json.loads(gh("api", view["apiUrl"]))
    expected = {p["name"]: (p["bytes"], p["sha256"]) for p in snapshot["parts"]}
    for name in (f"{tag}.json", snapshot["files_manifest"]):
        expected[name] = ((output / name).stat().st_size, sha(output / name))
    existing = {a["name"]: a for a in release["assets"]}
    pending = []
    for name, (size, digest) in expected.items():
        if name in existing:
            remote = existing[name]
            if remote["size"] != size or remote.get("digest") != "sha256:" + digest:
                raise ValueError(f"Existing release asset is not the exact snapshot file: {name}")
        else:
            pending.append(name)
    if pending and not release["draft"]:
        raise ValueError("Refusing to change a published snapshot")
    def upload(name):
        if sha(output / name) != expected[name][1]:
            raise ValueError(f"Local upload file changed: {name}")
        gh("release", "upload", tag, str(output / name), "--repo", repo)
        print(f"Uploaded {name}", flush=True)
    # Unique assets are independent. A failed upload leaves a resumable draft.
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        list(executor.map(upload, pending))
    verified = json.loads(gh("api", f"repos/{repo}/releases/{release['id']}"))
    actual = {a["name"]: a for a in verified["assets"]}
    for name, (size, digest) in expected.items():
        if name not in actual or actual[name]["size"] != size or actual[name].get("digest") != "sha256:" + digest:
            raise ValueError(f"Remote SHA256/size verification failed: {name}")
    if verified["draft"]:
        gh("release", "edit", tag, "--repo", repo, "--draft=false", "--latest=false")
    verified = json.loads(gh("api", f"repos/{repo}/releases/{release['id']}"))
    receipt = {"tag": tag, "release_id": release["id"], "url": verified["html_url"],
               "published": not verified["draft"], "verified_assets": len(expected),
               "verification": "GitHub server SHA256 and byte count matched every uploaded asset"}
    write_json(ROOT / "catalog" / "artifact_snapshots" / f"{tag}.published.json", receipt)
    return receipt


def git(args, cwd, *, capture=False):
    proc = subprocess.run(["git", *args], cwd=cwd, check=True, text=True,
                          stdout=subprocess.PIPE if capture else None)
    return proc.stdout.strip() if capture else None


def publish_lfs(root, output, tag):
    """Publish the same immutable archive using the repository's Git LFS route."""
    valid_tag(tag)
    snapshot = json.loads((output / f"{tag}.json").read_text())
    branch = f"artifacts/{tag}"
    repository = snapshot["repository"]
    private_target(repository)
    repo_url = f"https://github.com/{repository}.git"
    staging = output / "git-lfs-publish"
    if not staging.exists():
        staging.mkdir()
        git(["init", "-b", branch], staging)
        git(["remote", "add", "origin", repo_url], staging)
    if git(["remote", "get-url", "origin"], staging, capture=True) != repo_url:
        raise ValueError("Artifact staging repository points at another destination")
    for key in ("user.name", "user.email"):
        git(["config", key, git(["config", "--get", key], root, capture=True)], staging)
    git(["lfs", "install", "--local"], staging)
    git(["lfs", "track", "experiments.tar.zst.part-*"], staging)
    names = [part["name"] for part in snapshot["parts"]] + [f"{tag}.json", snapshot["files_manifest"]]
    for name in names:
        if Path(name).name != name:
            raise ValueError("Unsafe snapshot filename")
        source, target = output / name, staging / name
        if target.exists():
            if sha(target) != sha(source):
                raise ValueError(f"Different artifact in publication staging: {name}")
        else:
            os.link(source, target)
    for part in snapshot["parts"]:
        if sha(staging / part["name"]) != part["sha256"]:
            raise ValueError(f"Archive part changed: {part['name']}")
    git(["add", ".gitattributes", *names], staging)
    has_head = subprocess.run(["git", "rev-parse", "--verify", "HEAD"], cwd=staging, capture_output=True).returncode == 0
    if not has_head or git(["status", "--porcelain"], staging, capture=True):
        git(["commit", "-m", f"Preserve complete experiment snapshot {tag}"], staging)
    commit = git(["rev-parse", "HEAD"], staging, capture=True)
    remote = git(["ls-remote", "--heads", "origin", branch], staging, capture=True)
    if remote and remote.split()[0] != commit:
        raise ValueError("Artifact branch already has different contents; snapshots are immutable")
    git(["lfs", "fsck"], staging)
    git(["push", "origin", f"HEAD:refs/heads/{branch}"], staging)
    remote = git(["ls-remote", "--heads", "origin", branch], staging, capture=True)
    if not remote or remote.split()[0] != commit:
        raise ValueError("Published artifact branch does not match the local commit")
    receipt = {"tag": tag, "transport": "git-lfs", "repository": repository,
               "repository_url": repo_url, "branch": branch, "commit": commit,
               "url": f"https://github.com/{repository}/tree/{branch}", "published": True,
               "archive_parts": len(snapshot["parts"]),
               "verification": "Git LFS upload completed and remote branch commit matched; cold download verification is recorded separately"}
    write_json(root / "catalog" / "artifact_snapshots" / f"{tag}.published.json", receipt)
    return receipt


def download_lfs(cache, snapshot, receipt):
    """Fetch immutable LFS objects without materializing a second large worktree."""
    checkout = cache / "git-lfs-source"
    git(["lfs", "version"], ROOT)
    if not checkout.exists():
        git(["clone", "--no-checkout", "--depth", "1", "--single-branch", "--branch", receipt["branch"],
             receipt["repository_url"], str(checkout)], ROOT)
    if git(["rev-parse", "HEAD"], checkout, capture=True) != receipt["commit"]:
        raise ValueError("Artifact branch changed or local cache belongs to another snapshot")
    git(["lfs", "fetch", "origin", receipt["commit"]], checkout)
    env = git(["lfs", "env"], checkout, capture=True)
    media = next((line.split("=", 1)[1] for line in env.splitlines() if line.startswith("LocalMediaDir=")), None)
    if not media:
        raise ValueError("Git LFS did not report its object storage directory")
    for part in snapshot["parts"]:
        if Path(part["name"]).name != part["name"]:
            raise ValueError("Unsafe archive part filename")
        digest = part["sha256"]
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Invalid LFS object digest")
        source = Path(media) / digest[:2] / digest[2:4] / digest
        if source.stat().st_size != part["bytes"] or sha(source) != digest:
            raise ValueError(f"Downloaded LFS object failed SHA256/size verification: {part['name']}")
        target = cache / part["name"]
        if target.exists() and sha(target) == digest:
            continue
        # Only the generated download cache is replaced; restored user files are not.
        target.unlink(missing_ok=True)
        try:
            os.link(source, target)
        except OSError:
            shutil.copyfile(source, target)
    print(f"Verified {len(snapshot['parts'])} downloaded Git LFS archive parts", flush=True)


class _PartStream(io.RawIOBase):
    """Read verified archive parts as one stream without another disk copy."""

    def __init__(self, paths):
        super().__init__()
        self.paths = iter(paths)
        self.current = None

    def readable(self):
        return True

    def readinto(self, buffer):
        if self.closed:
            raise ValueError("Read from closed archive stream")
        if not buffer:
            return 0
        while True:
            if self.current is None:
                path = next(self.paths, None)
                if path is None:
                    return 0
                self.current = path.open("rb")
            count = self.current.readinto(buffer)
            if count:
                return count
            self.current.close()
            self.current = None

    def close(self):
        try:
            if self.current is not None:
                self.current.close()
        finally:
            super().close()


def _verified_parts(cache, snapshot):
    """Validate the entire input before creating any restored output files."""
    paths, combined_hash = [], hashlib.sha256()
    for part in snapshot["parts"]:
        if Path(part["name"]).name != part["name"]:
            raise ValueError("Unsafe archive part filename")
        path = cache / part["name"]
        if path.stat().st_size != part["bytes"]:
            raise ValueError(f"Corrupt archive part: {path.name}")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                digest.update(block)
                combined_hash.update(block)
        if digest.hexdigest() != part["sha256"]:
            raise ValueError(f"Corrupt archive part: {path.name}")
        paths.append(path)
    if combined_hash.hexdigest() != snapshot["archive_sha256"]:
        raise ValueError("Combined archive hash mismatch")
    return paths


def restore(root, cache, snapshot, manifest):
    import zstandard
    rows = {row["path"]: row for row in manifest["files"]}
    if len(rows) != len(manifest["files"]) or len(rows) != snapshot["file_count"]:
        raise ValueError("Duplicate paths or inconsistent manifest count")
    for name, row in rows.items():
        dest = destination(root, name)
        if dest.exists() and (not dest.is_file() or sha(dest) != row["sha256"]):
            raise FileExistsError(f"Local artifact differs; preserved without overwrite: {dest}")
    paths = _verified_parts(cache, snapshot)
    seen, created = set(), 0
    with io.BufferedReader(_PartStream(paths)) as raw, zstandard.ZstdDecompressor().stream_reader(raw) as reader:
        with tarfile.open(fileobj=reader, mode="r|") as archive:
            for member in archive:
                dest = destination(root, member.name)
                if member.isdir():
                    continue
                if not member.isfile() or member.name not in rows or member.name in seen:
                    raise ValueError(f"Unexpected, linked, or duplicate archive member: {member.name}")
                row = rows[member.name]
                if member.size != row["bytes"]:
                    raise ValueError(f"Archive size mismatch: {member.name}")
                seen.add(member.name)
                dest.parent.mkdir(parents=True, exist_ok=True)
                source = archive.extractfile(member)
                with tempfile.NamedTemporaryFile(dir=dest.parent, prefix=".td-restore-", delete=False) as staged:
                    staged_path, digest = Path(staged.name), hashlib.sha256()
                    try:
                        for block in iter(lambda: source.read(1024 * 1024), b""):
                            staged.write(block)
                            digest.update(block)
                        if digest.hexdigest() != row["sha256"]:
                            raise ValueError(f"Restored file hash mismatch: {member.name}")
                        staged.flush()
                        if not dest.exists():
                            os.link(staged_path, dest)  # Atomic creation; never overwrites.
                            created += 1
                        elif sha(dest) != row["sha256"]:
                            raise FileExistsError(f"Destination changed during restore: {dest}")
                    finally:
                        staged_path.unlink(missing_ok=True)
    if seen != set(rows):
        raise ValueError("Archive is missing manifest files")
    result = {"status": "restored_and_verified", "destination": str(root), "files_verified": len(seen),
              "files_created": created, "bytes": sum(row["bytes"] for row in rows.values())}
    write_json(cache / "restore-receipt.json", result)
    return result


def download_restore(root, tag, cache):
    valid_tag(tag)
    index = ROOT / "catalog" / "artifact_snapshots"
    snapshot = json.loads((index / f"{tag}.json").read_text())
    manifest_path = index / snapshot["files_manifest"]
    if sha(manifest_path) != snapshot["files_manifest_sha256"]:
        raise ValueError("Committed file-manifest hash mismatch")
    cache.mkdir(parents=True, exist_ok=True)
    publication = index / f"{tag}.published.json"
    receipt = json.loads(publication.read_text()) if publication.exists() else {}
    if receipt.get("transport") == "git-lfs":
        download_lfs(cache, snapshot, receipt)
        return restore(root, cache, snapshot, json.loads(manifest_path.read_text()))
    for part in snapshot["parts"]:
        if Path(part["name"]).name != part["name"]:
            raise ValueError("Unsafe archive part filename")
        path = cache / part["name"]
        if not path.exists() or sha(path) != part["sha256"]:
            print(f"Downloading {part['name']}", flush=True)
            gh("release", "download", tag, "--repo", snapshot["repository"], "--pattern", part["name"], "--dir", str(cache), "--clobber")
    return restore(root, cache, snapshot, json.loads(manifest_path.read_text()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("pack", "publish", "publish-lfs", "restore"))
    parser.add_argument("--tag", required=True, type=valid_tag)
    parser.add_argument("--directory", type=Path, help="Archive/cache directory; defaults to .artifacts/TAG")
    parser.add_argument("--private-store", action="store_true", help="Pack for the separate private artifact repository")
    args = parser.parse_args()
    output = (args.directory or ROOT / ".artifacts" / args.tag).resolve()
    if args.command == "pack":
        result = pack(ROOT, output, args.tag, repository=PRIVATE_STORE if args.private_store else REPO)
    elif args.command == "publish":
        result = publish(output, args.tag)
    elif args.command == "publish-lfs":
        result = publish_lfs(ROOT, output, args.tag)
    else:
        result = download_restore(ROOT, args.tag, output)
    print(json.dumps(result if args.command != "pack" else {"tag": args.tag, "files": result["file_count"], "parts": len(result["parts"])}, indent=2))


if __name__ == "__main__":
    main()

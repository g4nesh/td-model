"""Portable frames and immutable restore, using temporary fixtures only."""
import fcntl
import json
import os
from pathlib import Path

import pytest

from scripts import experiment_archive as archive, retrieval_snapshot as snap

pytest.importorskip("zstandard")


@pytest.fixture
def study(tmp_path):
    pod = tmp_path/"pod"
    for directory in (snap.DATA, *(snap.RUN/n for n in snap.STUDIES), *map(Path, snap.PILOTS)):
        (pod/directory).mkdir(parents=True)
        (pod/directory/"item.json").write_text(str(directory))
    for name in (*snap.RECEIPTS, "pilot-graph-320.log", "pilot-graph-512.log"):
        (pod/name).write_text(name)
    (pod/snap.RUN/"queue.lock").touch()
    (pod/snap.RUN/"gpu-123.csv").write_text("1,2,3")
    (pod/snap.RUN/"pair0"/("f"*105+".pt")).write_bytes(os.urandom(9021))
    # The real pilots and receipts are hard-linked into the individual studies.
    os.link(pod/"weights.json", pod/snap.RUN/"pair0/weights.json")
    # These files must never enter the inventory.
    for rel in ("data/prior/source.txt", "runs/other/old.pt", "weights/model.safetensors",
                "cache/example", ".env", "queue-old.log", "scripts/example.py",
                str(snap.RUN/"wrong/key.json")):
        (pod/rel).parent.mkdir(exist_ok=True, parents=True)
        (pod/rel).write_bytes(b"unrelated")
    return pod, pod/"retrieval-export", tmp_path/"mac"


def export(pod, out):
    receipt = snap.plan(pod, out, span=1453)
    assert receipt["parts"] > 2 and not receipt["missing"]
    assert list(out.iterdir()) == [out/snap.PLAN]
    for i in reversed(range(receipt["parts"])):
        part = snap.emit(pod, out, i)
        assert snap.verify(out, receipt["pin"], i) == part
        assert part["bytes"] <= snap.LIMIT
    return receipt["pin"]


def test_compatible_with_standard_release_restore_and_exact_allowlist(study):
    pod, out, mac = study
    pin = export(pod, out)
    result = snap.ingest(mac, out, pin, "retrieval-test")
    files = out/result["files_manifest"]
    manifest = json.loads(files.read_bytes())
    assert archive.sha(files) == result["files_manifest_sha256"]
    assert manifest["file_count"] == result["file_count"] == 19
    assert not manifest["missing_inputs"]
    assert not (out/"experiments.tar.zst").exists()
    assert (mac/"catalog/artifact_snapshots"/files.name).read_bytes() == files.read_bytes()
    receipt = archive.restore(mac, out, result, manifest)
    assert receipt["files_verified"] == receipt["files_created"] == 19
    for row in manifest["files"]:
        dst = Path(row["path"])
        src = dst.relative_to(snap.RUN/"pod") if snap.RUN/"pod" in dst.parents else dst
        assert (mac/dst).read_bytes() == (pod/src).read_bytes() != b"unrelated"
    assert (mac/snap.RUN/"pod/weights.json").read_bytes() == (mac/snap.RUN/"pair0/weights.json").read_bytes()
    with pytest.raises(FileExistsError):
        snap.ingest(mac, out, pin, "retrieval-test")


def test_busy_queue_and_failed_inputs_cannot_be_silently_repacked(study):
    pod, out, _ = study
    with (pod/snap.RUN/"queue.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(BlockingIOError):
            snap.plan(pod, out)
    (pod/"corpus.log").unlink()
    receipt = snap.plan(pod, out)
    assert receipt["missing"] == ["corpus.log"]
    with pytest.raises(FileExistsError):
        snap.plan(pod, out)
    changed = pod/snap.RUN/"pair1/item.json"
    old = changed.read_bytes()
    changed.write_bytes(b"x"*len(old))
    with pytest.raises(ValueError, match="differs from plan"):
        snap.emit(pod, out, 0)
    assert list(out.iterdir()) == [out/snap.PLAN]
    changed.write_bytes(old)
    (pod/"corpus.log").touch()
    with pytest.raises(ValueError, match="inventory changed"):
        snap.emit(pod, out, 0)


def test_reclaiming_one_staged_frame_and_regenerating(study):
    pod, out, _ = study
    receipt = snap.plan(pod, out, span=1111)
    with pytest.raises(ValueError, match="Unknown part"):
        snap.emit(pod, out, -1)
    frame = snap.emit(pod, out, 2)
    with pytest.raises(FileExistsError):
        snap.emit(pod, out, 2)
    (out/frame["name"]).unlink()
    assert snap.emit(pod, out, 2, receipt["pin"]) == frame


@pytest.mark.parametrize("rel", [".env", ".ssh/id_ed25519", "weights/model.pt", "cache/item", "token.key"])
def test_disallowed_nested_input(study, rel):
    pod, out, _ = study
    path = pod/snap.RUN/"pair0"/rel
    path.parent.mkdir(exist_ok=True)
    path.touch()
    with pytest.raises(ValueError, match="Unsafe path"):
        snap.plan(pod, out)
    assert not (out/snap.PLAN).exists()


def test_symlink_is_rejected(study):
    pod, out, _ = study
    (pod/"pilot-graph-320/link").symlink_to(pod/".env")
    with pytest.raises(ValueError, match="Linked"):
        snap.plan(pod, out)


@pytest.mark.parametrize("problem", ["pin", "file", "part", "combined", "path"])
def test_invalid_download_never_writes_catalog(study, problem):
    pod, out, mac = study
    pin = export(pod, out)
    plan = json.loads((out/snap.PLAN).read_bytes())
    if problem == "part":
        p = out/plan["parts"][0]["name"]
        raw = p.read_bytes()
        p.write_bytes(bytes([raw[0] ^ 1])+raw[1:])
        with pytest.raises(ValueError, match="Downloaded part"):
            snap.verify(out, pin, 0)
    elif problem == "pin":
        pin = "0"*64
    else:
        if problem == "file":
            plan["manifest"]["files"][0]["sha256"] = "f"*64
        elif problem == "combined":
            plan["archive_sha256"] = "0"*64
        else:
            plan["manifest"]["files"][0]["path"] = str(snap.DATA/"../escape")
        (out/snap.PLAN).write_text(json.dumps(plan))
        pin = archive.sha(out/snap.PLAN)
    with pytest.raises(ValueError):
        snap.ingest(mac, out, pin, "retrieval-test")
    assert not (mac/"catalog").exists()
    assert not (out/"retrieval-test.json").exists()

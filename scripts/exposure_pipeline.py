"""Finish the two independently launched search banks, including a verified export.

Use a dedicated process in the project root. No pod or network administration.
The separate bank command and this queue can outlive a notebook session.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from pathlib import Path
import shutil
import time
import zipfile

from scripts import agent_pipeline, agent_qwen, exposure_freeze, exposure_report
from scripts import exposure_search, exposure_snapshot
from tdmodel.horizon_collect import now
from tdmodel.horizon_metrics import check, read
from tdmodel.trajectory_collect import file_sha, write_json


def wait_bank(root, gpu, deadline, poll=15):
    """Do not expose an incomplete or altered bank to the agent."""
    shard = root / "search" / f"complete{gpu}.json"
    since = time.monotonic()
    last = -1
    while not shard.exists():
        check(time.monotonic() < deadline, "Timeout awaiting bank")
        check(not any((root/"search"/"final").glob("*.failed.json")), "Failed search")
        # Each replica is assigned to just one GPU.
        count = sum(1 for _ in (root/"search"/"final").glob(f"*-s{gpu}-*.pt"))
        if count != last:
            last, since = count, time.monotonic()
        check(time.monotonic()-since < 900, f"Stalled search on {gpu}")
        time.sleep(poll)
    # The worker creates its receipt directly. Allow it to close the JSON file.
    for attempt in range(3):
        try:
            read(shard)
            break
        except ValueError:
            if attempt == 2:
                raise
            time.sleep(1)


def check_checkpoints(root, phase, gpu):
    receipt = read(root/phase/f"complete{gpu}.json")
    check(receipt["status"] == "completed" and receipt["phase"] == phase and
          receipt["gpu"] == gpu and not receipt["interrupted"], "Incomplete bank")
    for rid, item in receipt["records"].items():
        path = root/phase/"final"/rid
        check(file_sha(path.with_suffix(".json")) == item["final"] and
              file_sha(path.with_suffix(".pt")) == item["checkpoint"], f"Changed {phase} {rid}")


def worker(root, gpu, phase, command):
    """Skip only closed successes with matching logs. Leave failed logs intact."""
    receipt = root/"logs"/f"{phase}-{gpu}.json"
    if receipt.exists():
        prior = read(receipt)
        check(prior["phase"] == phase and prior["gpu"] == gpu and prior["exit"] == 0 and
              file_sha(receipt.with_suffix(".log")) == prior["log"], "Worker needs review")
        return
    agent_pipeline.run_child(root, gpu, phase, command)


def release_cache(root, folder):
    """Remove only public, re-downloadable weight shards from this job's scratch cache."""
    check(folder == Path("/workspace/q32") and folder.resolve() == folder and
          root.resolve() == Path("/workspace/td-exposure-1228/runs")/exposure_snapshot.TAG,
          "Only the dedicated scratch cache may be released")
    check((root/"choices.json").is_file(), "Missing choices")
    agent_qwen.verify_folder(root, folder)
    hashes = read(root/"weights.json")["sha256"]
    names = sorted(k for k in hashes if k.endswith(".safetensors"))
    check(len(names) == 17 and all(Path(n).name == n for n in names), "Unexpected weight names")
    for name in names:
        (folder/name).unlink()
    write_json(root/"logs/cache.json", dict(released=names, finished=now(),
               weights_sha256=file_sha(root/"weights.json"), choices=file_sha(root/"choices.json")))


def browser_bundle(directory, result):
    """One optional Jupyter download. Read the large parts in place on the Mac."""
    check(directory.resolve() == Path(result["directory"]).resolve(), "Export path mismatch")
    bundle = directory / (exposure_snapshot.TAG+".zip")
    check(shutil.disk_usage(directory).free > result["archive_bytes"] + 2**30,
          "Download the separate parts instead")
    with zipfile.ZipFile(bundle, "x", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        for item in result["assets"]:
            name = item["name"]
            check(Path(name).name == name and file_sha(directory/name) == item["sha256"],
                  "Unexpected or changed asset")
            z.write(directory/name, name)
    receipt = dict(bundle=str(bundle), bytes=bundle.stat().st_size, sha256=file_sha(bundle),
                   snapshot_sha256=result["sha256"])
    write_json(directory/"bundle.json", receipt)
    print(now(), "Bundle ready", receipt, flush=True)


def finish(root, folder, output, release=False, bundle=False):
    check(root.resolve() == (Path.cwd()/"runs"/exposure_snapshot.TAG).resolve(), "Wrong run root")
    exposure_freeze.verify(root)
    deadline = time.monotonic() + 7*3600
    with exposure_search.binding() as search:
        search.verify_lock(root)

        def infer(gpu):
            wait_bank(root, gpu, deadline)
            search.validate(root, gpu)
            check_checkpoints(root, "search", gpu)
            worker(root, gpu, "agent", ["scripts.exposure_search", str(root), "--gpu", str(gpu),
                                        "--folder", str(folder), "--resume"])

        def deploy(gpu):
            worker(root, gpu, "deploy", ["scripts.exposure_bank", str(root), "--gpu", str(gpu),
                                          "--phase", "deploy"])
            check_checkpoints(root, "deploy", gpu)

        with ThreadPoolExecutor(max_workers=2) as pool:
            print(now(), "Waiting for both search banks", flush=True)
            list(pool.map(infer, (0, 1)))
            search.seal(root, audit=(root/"choices.json").is_file())
            if release and not (root/"logs/cache.json").exists():
                release_cache(root, folder)
            list(pool.map(deploy, (0, 1)))
    print(now(), "Auditing all choices and test deployments", flush=True)
    if (root/"report").exists():
        result, _ = exposure_report.analyze(root)
        check(result == read(root/"report/summary.json"), "Existing report differs")
    else:
        exposure_report.report(root, root/"report")
    print(now(), "Report ready", flush=True)
    if output is not None:
        need = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
        check(shutil.disk_usage(output).free > need+2**30, "Insufficient export space")
        result = exposure_snapshot.pack(Path.cwd(), output, Path("/"))
        print(now(), "Verified export", result["directory"], result["sha256"], flush=True)
        if bundle:
            browser_bundle(Path(result["directory"]), result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--folder", type=Path, default=Path("/workspace/q32"))
    parser.add_argument("--export", type=Path)
    parser.add_argument("--release-scratch-weights", action="store_true")
    parser.add_argument("--browser-bundle", action="store_true")
    args = parser.parse_args(argv)
    if args.browser_bundle and not args.export:
        parser.error("--browser-bundle requires --export")
    # Hold the orchestration lock outside the immutable snapshot roots.
    with (args.root.parent/(args.root.name + ".queue.lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finish(args.root, args.folder, args.export, args.release_scratch_weights, args.browser_bundle)


if __name__ == "__main__":
    main()

"""Complete the two-device study after launching bank workers and recipe_search.

Start in the project directory with no other jobs on either device apart from
the two bank workers and Qwen. All products are resumable. No pod power actions.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

from tdmodel.horizon_metrics import check, read


def launch(module, args, device, asynchronous=False):
    print(time.strftime("%Y-%m-%d %T UTC", time.gmtime()), module, *args, f"GPU {device}", flush=True)
    cmd = [sys.executable, "-u", "-m", "scripts.recipe_"+module, *map(str, args)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(device), OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    if module in ("train","finish"):
        env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    if asynchronous:
        return subprocess.Popen(cmd, env=env)
    subprocess.run(cmd, env=env, check=True)


def missing(root, rows):
    return [r for r in rows if not (root/"bank"/(r["id"]+".json")).exists()]


def help_bank(root, rows, needed):
    # The first worker advances through even rows. Only take the opposite end,
    # keeping a margin and using the trainer's per-row locks to prevent races.
    while True:
        todo = missing(root,rows)
        eligible = [r for r in todo if needed is None or r["id"] in needed]
        if not eligible:
            break
        if len(todo) < 6 or eligible[-1] in todo[:3]:
            if needed is None:
                break
            time.sleep(4)
            continue
        row = eligible[-1]
        from scripts import recipe_train
        print("Assisting on device 1", row["id"], flush=True)
        recipe_train.run([row],root/"bank")


def complete(root, folder):
    rows = read(root/"bank.json")
    check(len(rows) == 480, "Wrong bank")
    while len(list((root/"decisions").glob("*-gen.json"))) < 24:
        time.sleep(5)
    launch("unwrap",[root],1)
    launch("revision",["drafts",root],1)
    while missing(root, rows[1::2]):
        time.sleep(4)
    if read(root/"drafts.json"):
        launch("train",[root/"drafts.json",root/"drafts"],1)
    saved = read(root/"unwrapped.json")
    needed = {r["id"] for r in rows if all(r[k] == v for k,v in saved[r["task"]]["qwen"].items())}
    if any(not (root/"bank"/(k+".json")).exists() for k in needed):
        # Run the helper in a subprocess so its CUDA allocations are released before inference.
        launch("finish", [root,folder,"--help-drafts"],1)
    if len(list((root/"revisions").glob("*.json"))) < 24:
        launch("revision", ["issue",root,"--model",folder],1)
    launch("finish", [root,folder,"--help-bank"],1)
    while missing(root, rows) or len(list((root/"decisions").glob("*-menu.json"))) < 24:
        time.sleep(4)
    launch("refit",[root],0)
    launch("companion",["plan",root],0)
    launch("stability",["plan",root],0)
    # Reconstruct actual encoded revision prompts while both GPUs run the tests.
    for kind in ("refit","extra","repeat"):
        jobs = read(root/(kind+".json"))
        if not jobs:
            continue
        workers = [launch("train",[root/(kind+".json"), root/kind,
                         "--worker",k,"--workers",2],k,True) for k in range(2)]
        if kind == "refit":
            with (Path("work")/"revision-check.json").open("w") as f:
                rc = subprocess.call([sys.executable, "-m", "scripts.recipe_revision",
                                     "audit",root,"--model",folder],stdout=f)
            print("Revision check exit", rc,flush=True)
        statuses = [w.wait() for w in workers]
        check(statuses == [0,0], f"Worker failure in {kind}, {statuses}")
        check(len(list((root/kind).glob("*.json"))) == len(jobs), "Incomplete study")
    print("All training jobs completed",flush=True)
    with (Path("work")/"token-check.json").open("w") as f:
        subprocess.run([sys.executable,"-m","scripts.recipe_verify",root,"--tokenizer",folder],
                       stdout=f,check=True)
    print("Token audit completed",flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("model",type=Path)
    ap.add_argument("--help-bank",action="store_true")
    ap.add_argument("--help-drafts",action="store_true")
    args = ap.parse_args()
    if args.help_bank or args.help_drafts:
        rows = read(args.root/"bank.json")[::2]
        requested = None
        if args.help_drafts:
            saved = read(args.root/"unwrapped.json")
            requested = {r["id"] for r in rows
                         if all(r[k] == v for k, v in saved[r["task"]]["qwen"].items())}
        help_bank(args.root,rows,requested)
    else:
        complete(args.root, args.model)

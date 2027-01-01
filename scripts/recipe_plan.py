"""Generate sealed Transformer trajectories for the recipe proposal study."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from scripts.overnight_fit import parameters

ROOT = Path("runs/recipe-2027-01-01")
DATA = Path("data/recipe-20270101")
BOOKS = (161,821,3177,1259,3457,143,3836,155,286,768,573,1661)
FOLD = 65536
TRAIN = (65536, 393216)
PROBES = ("P0","P1","P2","P3")
GRID = ("M02","M06","M10")
DEVELOPMENT = 1155


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save(path, obj):
    raw = (json.dumps(obj, sort_keys=True, allow_nan=False, indent=2)+"\n").encode()
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"refusing to overwrite {path}")
    else:
        with path.open("xb") as f:
            f.write(raw)


def overlap(x, y):
    # Every common 128-byte span contains an aligned 64-byte block of x.
    blocks = set(x[i:i+64] for i in range(0,len(x)-63,64))
    return any(y[i:i+64] in blocks for i in range(len(y)-63))


def prepare(n, source):
    raw = (source/f"{n}.txt").read_bytes()
    header = raw[:raw.index(b"*** START")].decode("utf8")
    assert "Language: English" in header
    start = raw.index(b"\n",raw.index(b"*** START"))+12000
    length = (TRAIN[-1] if n!=DEVELOPMENT else TRAIN[0])+FOLD*2
    assert raw.rindex(b"*** END") > start+length
    # Place two full folds after the largest training span, never overlapping.
    body = raw[start:start+length]
    tr, va, te = body[:-2*FOLD], body[-2*FOLD:-FOLD],body[-FOLD:]
    for a,b in ((tr,va),(tr,te),(va,te)):
        if overlap(a,b):
            raise ValueError(f"duplicate passage in {n}")
    path = DATA/f"pg{n}.txt"
    DATA.mkdir(parents=True,exist_ok=True)
    for f, blob in [(path,body),(DATA/f"source{n}.txt",raw)]:
        if f.exists():
            assert f.read_bytes()==blob
        else:
            f.write_bytes(blob)
    return dict(ebook=n,title=re.search("Title: (.*)",header)[1].strip(),
                author=re.search("Author: (.*)",header)[1].strip(),
                url=f"https://www.gutenberg.org/cache/epub/{n}/pg{n}.txt",
                source_sha256=sha(raw),corpus=str(path),offset=start,length=length,
                sha256=sha(body),validation=sha(va),test=sha(te),
                train={str(size):sha(tr[:size]) for size in TRAIN if size<=len(tr)})


def recipes():
    # Full factorial options, using the decay convention appropriate for each optimizer.
    main=[dict(id=f"M{idx:02d}",lr=lr,optimizer=opt,schedule=s,wd=wd)
          for idx,(lr,(opt,wd),s) in enumerate(
            ( (lr,o,s) for lr in (.0002,.00055,.0011,.0022)
              for o in (("Adam",.0001),("AdamW",.075)) for s in ("cosine","flat")))]
    initial=[dict(id=f"P{i}",lr=lr,optimizer=o,schedule=s,wd=w)
             for i,(lr,o,s,w) in enumerate([
             (.00032,"Adam","cosine",.0001),(.0016,"Adam","flat",.0001),
             (.00032,"AdamW","flat",.075),(.0016,"AdamW","cosine",.075)])]
    return initial+main


def plan(book, count):
    size = TRAIN[count]
    large = BOOKS.index(book)>=8
    arch, width, depth = ("swiglu",640,8) if large else ("gelu",384,6)
    params = parameters(arch,width,depth)
    task = f"b{book}r{count}"
    return [dict(r,id=task+"-"+r["id"],task=task,option=r["id"],corpus=str(DATA/f"pg{book}.txt"),
                 seed=610000+BOOKS.index(book),train_bytes=size,steps=1600,batch=16,
                 width=width,layers=depth,architecture=arch,parameters=params,test=False) for r in recipes()]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    source=parser.parse_args().source
    old = {json.loads(p.read_text()).get("source",{}).get("ebook")
           for p in Path("data").glob("*text*/*/manifest.json")}
    assert not old.intersection(BOOKS)
    data = [prepare(n,source) for n in (*BOOKS,DEVELOPMENT)]
    assert len(set(d["author"] for d in data))==len(data)
    save(ROOT/"books.json", data)
    dev = [dict(r,id=f"pilot{i}",task="pilot",seed=5061,corpus=data[-1]["corpus"])
           for i,r in enumerate(plan(BOOKS[0],0)[:4])]
    save(ROOT/"pilot.json",dev)
    # Pair both devices within each book. No information about the test fold goes to a policy.
    for tier,books in [("core",BOOKS[:8]),("large",BOOKS[8:])]:
        rows=[row for n in books for k in (0,1) for row in plan(n,k)]
        save(ROOT/f"{tier}.json",rows)


if __name__ == "__main__":
    main()

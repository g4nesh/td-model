"""Private, verified browser transfer for the two scale studies.

Run export on the GPU after both workers stop, then receive on the Mac with
the exact byte digest shown on the GPU. Never load checkpoint pickles here.
Pack only this collection into the normal private release format.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
import zipfile

from scripts import agent_snapshot as scan, experiment_archive as archive
from scripts import scale_queue as scale, factor_queue as factor
from tdmodel.horizon_metrics import check, read

TAG='scale-search-2026-12-29'
STUDIES=(scale,factor)
DATA=[m.books.DEFAULT_ROOT for m in STUDIES]
RUNS=[m.ROOT for m in STUDIES]
ROOTS=[*DATA,*RUNS]
EXTRAS=['corpus.log','profile0.log','profile1.log','queue.log','factor-data.log','factor.log']


def safe(name):
    p=Path(name)
    check(not p.is_absolute() and name==p.as_posix() and '..' not in p.parts and
          any(root in p.parents for root in ROOTS) and
          p.suffix in ('.pt','.json','.log','.csv','.lock','.txt') and
          not scan.SENSITIVE.search(name.encode()),'Unexpected archive path')
    return p


def inventory():
    result={}
    for root in ROOTS:
        for f in sorted(root.rglob('*')):
            check(not f.is_symlink(),'No links')
            if f.is_file():
                safe(str(f))
                result[str(f)]=dict(size=f.stat().st_size,sha=archive.sha(f))
    return result


def export(path):
    for m in STUDIES:
        check(read(m.ROOT/'verified.json')['sealed']==archive.sha(m.ROOT/'sealed.json'),'Incomplete')
        for b in m.books.CORPORA:
            m.books.audit_dataset(b)
    logs=scale.ROOT/'session'
    logs.mkdir(exist_ok=True)
    for name in EXTRAS:
        if not (logs/name).exists():
            shutil.copyfile(name,logs/name)
        check(archive.sha(name)==archive.sha(logs/name),'Log changed')
    manifest=inventory()
    check(shutil.disk_usage(path.parent).free>sum(x['size'] for x in manifest.values())+500_000_000,
          'Insufficient transfer space')
    with zipfile.ZipFile(path,'x',allowZip64=True) as z:
        for name in manifest:
            z.write(name,name,zipfile.ZIP_STORED if name.endswith('.pt') else zipfile.ZIP_DEFLATED)
        z.writestr('transfer.json',json.dumps(manifest,sort_keys=True))
    check(inventory()==manifest,'Snapshot changed during transfer')
    print(path,archive.sha(path),path.stat().st_size,len(manifest),flush=True)


def receive(path,digest):
    check(len(digest)==64 and archive.sha(path)==digest,'Transfer digest mismatch')
    with zipfile.ZipFile(path) as z:
        manifest=json.loads(z.read('transfer.json'))
        check(len(z.namelist())==len(manifest)+1 and set(z.namelist())==set(manifest)|{'transfer.json'},
              'Member set mismatch')
        for name,row in manifest.items():
            dest=archive.destination(Path('.'),str(safe(name)))
            if dest.exists():
                check(dest.is_file() and archive.sha(dest)==row['sha'],'Existing file differs')
                continue
            dest.parent.mkdir(parents=True,exist_ok=True)
            with z.open(name) as src, tempfile.NamedTemporaryFile(dir=dest.parent) as temp:
                shutil.copyfileobj(src,temp,4*1024**2)
                temp.flush()
                check(archive.sha(temp.name)==row['sha'] and temp.tell()==row['size'],'Damaged transfer')
                os.link(temp.name,dest)
    check(inventory()==manifest,'Unexpected local files')
    print('Verified',len(manifest),'members and full transfer')


def pack():
    for m in STUDIES:
        m.audit()
    files=inventory()
    for path in [scale.plan.HISTORY,scale.plan.WEIGHTS]:
        # Existing receipts are small and necessary for offline replays.
        files[path]=dict(size=Path(path).stat().st_size,sha=archive.sha(path))
    dest=Path('.artifacts')/TAG
    with tempfile.TemporaryDirectory(dir='.artifacts') as d:
        stage=Path(d)
        for name in files:
            src=Path(name)
            if src.suffix=='.pt':
                with zipfile.ZipFile(src) as z:
                    check('archive/data.pkl' in z.namelist(),'Unexpected model format')
                    with z.open('archive/data.pkl') as stream:
                        scan._scan_bytes(stream,src)
            else:
                scan._scan(src)
            target=stage/src
            target.parent.mkdir(parents=True,exist_ok=True)
            os.link(src,target)
        # Bound memory while keeping the number of release pieces small.
        from unittest.mock import patch
        with patch.object(archive,'CHUNK',512*1024**2):
            snap=archive.pack(stage,dest,TAG)
        check(len(files)==snap['file_count'],'Incomplete archive')
        for p in (stage/'catalog/artifact_snapshots').glob('*.json'):
            target=Path('catalog/artifact_snapshots')/p.name
            with target.open('xb') as out:
                out.write(p.read_bytes())
    print(TAG,snap['file_count'],snap['archive_bytes'],len(snap['parts']))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command',choices=('export','receive','pack'))
    ap.add_argument('path',type=Path,nargs='?')
    ap.add_argument('--sha',default='')
    a=ap.parse_args()
    if a.command=='export':
        export(a.path)
    elif a.command=='receive':
        receive(a.path,a.sha)
    else:
        pack()

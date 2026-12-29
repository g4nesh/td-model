"""Supplemental crossed menu, sharing the audited scale kernel and GPU profiles.

Freeze on the committed checkout, then launch after the main queue verifies.
No changes to earlier bindings or queues. Does not control pod power.
"""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
from unittest.mock import patch

from scripts import factor_policy as policy, factor_text as books
from scripts import scale_queue as q
from scripts.scale_plan import kernel, read, check, file_sha, write_json
from tdmodel.horizon_collect import now

ROOT = Path('runs/factor-2026-12-29')
PREVIOUS = q.ROOT
SOURCES = ('scripts/factor_queue.py','scripts/factor_text.py','scripts/factor_policy.py',
           'docs/factor-search.md','catalog/factor-text-20261229/sources.json')


def contexts():
    items = {}
    for b, book in enumerate(books.CORPORA):
        for size in (60000,180000):
            for rep in range(2):
                key = f'factor-{book}-{size//1000}k-{rep}'
                items[key] = dict(key=key,tier='factor',dataset=book,seed=930000+2*b+rep,
                                  deploy_seed=940000+2*b+rep,train_bytes=size,width=1152,
                                  parameters=kernel.parameters(1152),gpu=(b+rep+size//180000)%2,
                                  configs=policy.configs(),cap=1200,reserve=300)
    check(len(items)==8,'Wrong number of factor contexts')
    return items


ITEMS = contexts()


def lock(source):
    return dict(source=source,profiles_from=q.verify(),items=ITEMS,policies=list(policy.METHODS),
                sources={k:file_sha(k) for k in SOURCES},targets=6*q.policy.FULL,
                model=q.policy.lm.MODEL,revision=q.policy.lm.REV,usd_per_second=4.39/7200)


def verify():
    frozen = read(ROOT/'freeze.json')
    check(frozen==lock(frozen['source']), 'Factor plan changed')
    return file_sha(ROOT/'freeze.json')


def freeze():
    ROOT.mkdir(parents=True,exist_ok=True)
    source=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    subprocess.run(['git','diff','--exit-code','HEAD','--',*SOURCES],check=True)
    subprocess.run(['git','ls-files','--error-unmatch','--',*SOURCES],stdout=subprocess.DEVNULL,check=True)
    write_json(ROOT/'freeze.json',lock(source))
    print(verify(),len(ITEMS),len(policy.METHODS))


@contextmanager
def location():
    # load_curve and train use the plan's generic row factory. Do not alter
    # the previous lock, source bindings, book lists or plan on disk.
    with patch.multiple(q, ROOT=ROOT, books=books):
        yield


def replay(c,bank,selector,llm=None):
    path=ROOT/'actions'/(c['key']+'.json')
    def receipt(query):
        d=read(ROOT/'agent'/str(c['gpu'])/(q.policy.lm.digest(query)+'.json'))
        check(d['gpu']==c['gpu'] and d['revision']==q.policy.lm.REV and d['model']==q.policy.lm.MODEL
              and d['weights']==file_sha(ROOT/'weights.json') and d['source']==file_sha(q.policy.lm.__file__),
              'Changed inference receipt')
        return d
    if llm is not None and not path.exists():
        actions={k:policy.decide(k,c,c['configs'],bank,selector,llm) for k in policy.METHODS}
        write_json(path,actions)
    actions=read(path)
    check(set(actions)==set(policy.METHODS),'Missing factor policy')
    for k,a in actions.items():
        policy.decide(k,c,c['configs'],bank,selector,receipt,a)
    return actions


def load(c,i,deploy,binding):
    with location():
        return q.load_curve(c,i,deploy,binding)


def worker(phase,gpu):
    check(os.environ.get('CUDA_VISIBLE_DEVICES')==str(gpu),'Wrong GPU')
    binding=verify()
    if phase=='profile':
        path=ROOT/'profile'/str(gpu)
        path.mkdir(parents=True,exist_ok=True)
        for j,(wd,batch,optimizer) in enumerate(policy.BUNDLES):
            row=dict(width=1152,steps=policy.FULL//(batch*64),batch=batch,optimizer=optimizer,
                     lr=.00062,wd=wd,schedule='cosine')
            dest=path/f'{j}.json'
            if not dest.exists():
                write_json(dest,dict(row=row,binding=binding,**kernel.preflight(row)))
            print(now(),j,read(dest)['status'],flush=True)
        return
    if phase=='select':
        selector=q.policy.frozen.build(read(q.plan.HISTORY))
        llm=q.policy.lm.Qwen(ROOT,q.QWEN,gpu)
    if phase=='deploy':
        sealed=read(ROOT/'sealed.json')
        check(sealed['binding']==binding,'Factor binding changed')
        binding=file_sha(ROOT/'sealed.json')
    for key,c in ITEMS.items():
        if c['gpu']!=gpu:
            continue
        if phase=='search':
            ids=list(range(32))
            random.Random(c['seed']+c['train_bytes']+9973).shuffle(ids)
            with location():
                q.train(c,ids,False,binding)
        elif phase=='select':
            bank=[load(c,i,False,binding) for i in range(32)]
            replay(c,bank,selector,llm)
            print(now(),key,'selected',flush=True)
        elif phase=='deploy':
            choices=sealed['choices'][key]
            save=choices['blend50'] if key==next(iter(ITEMS)) else None
            with location():
                q.train(c,sorted(set(choices.values())),True,binding,save)
        else:
            raise ValueError(phase)


def precheck():
    bindings=q.precheck()
    binding=verify()
    for j,(wd,batch,optimizer) in enumerate(policy.BUNDLES):
        ref=None
        for gpu in (0,1):
            path=ROOT/'profile'/str(gpu)/f'{j}.json'
            r=read(path)
            check(r['binding']==binding and r['status']=='passed' and r['rtol']==r['atol']==0 and
                  r['row']==dict(width=1152,steps=policy.FULL//(batch*64),batch=batch,optimizer=optimizer,
                                 lr=.00062,wd=wd,schedule='cosine') and
                  r['runtime']['gpu']==str(gpu) and r['projected_fit_s']>0
                  and r['profile_validation']<5.55, 'Bad supplemental profile')
            check(ref is None or ref==r['profile_validation'],'Device mismatch')
            ref=r['profile_validation']
            bindings[str(path)]=file_sha(path)
    return bindings


def seal():
    binding=verify()
    selector=q.policy.frozen.build(read(q.plan.HISTORY))
    choices,hashes={},{}
    for key,c in ITEMS.items():
        bank=[load(c,i,False,binding) for i in range(32)]
        actions=replay(c,bank,selector)
        choices[key]={k:a['choice'] for k,a in actions.items()}
        hashes[key]=q.policy.lm.digest([bank,actions])
    q.ensure(ROOT/'sealed.json',dict(binding=binding,choices=choices,hashes=hashes,
             profiles=precheck(),weights=file_sha(ROOT/'weights.json')))
    return file_sha(ROOT/'sealed.json')


def audit():
    binding=seal()
    choices=read(ROOT/'sealed.json')['choices']
    deployments={k:{str(i):q.policy.lm.digest(load(c,i,True,binding))
                    for i in sorted(set(choices[k].values()))} for k,c in ITEMS.items()}
    q.ensure(ROOT/'verified.json',dict(sealed=binding,deployments=deployments))


def launch():
    verify()
    for b in books.CORPORA:
        books.audit_dataset(b)
    # The first queue owns this lease for its entire run. Allow a waiting
    # supplement to proceed only after the primary verification completed.
    with (PREVIOUS/'queue.lock').open('r') as lease:
        print(now(),'waiting for main queue',flush=True)
        fcntl.flock(lease,fcntl.LOCK_EX)
        check(read(PREVIOUS/'verified.json')['sealed']==file_sha(PREVIOUS/'sealed.json'),
              'Incomplete main study')
        check(shutil.disk_usage(ROOT).free>1_000_000_000,'Storage reserve')
        q.ensure(ROOT/'weights.json',read(q.plan.WEIGHTS))
        for d in ('actions','curves','logs'):
            (ROOT/d).mkdir(exist_ok=True)
        tag=str(time.time_ns())
        with (ROOT/'logs'/f'gpu-{tag}.csv').open('x') as out:
            counter=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,index,utilization.gpu,memory.used',
                                      '--format=csv,noheader,nounits','-l','10'],stdout=out)
            try:
                for phase in ('profile','search','select','deploy'):
                    if phase=='search':
                        q.ensure(ROOT/'profiles.json',precheck())
                    if phase=='deploy':
                        print(now(),'sealed',seal(),flush=True)
                    if (ROOT/f'{phase}.done.json').exists():
                        continue
                    print(now(),phase,flush=True)
                    jobs=[]
                    for gpu in (0,1):
                        with (ROOT/'logs'/f'{phase}-{gpu}-{tag}.log').open('x') as log:
                            jobs.append(subprocess.Popen([sys.executable,'-B','-u','-m','scripts.factor_queue',phase,str(gpu)],
                                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),stdout=log,stderr=subprocess.STDOUT,
                                pass_fds=(lease.fileno(),)))
                    codes=[j.wait() for j in jobs]
                    check(codes==[0,0], f'Inspect {phase} failures {codes}')
                    write_json(ROOT/f'{phase}.done.json',dict(completed=now(),codes=codes))
                audit()
                print(now(),'verified',flush=True)
            finally:
                counter.terminate()
                counter.wait()


if __name__=='__main__':
    cmd=sys.argv[1]
    if cmd=='freeze':
        freeze()
    elif cmd=='launch':
        launch()
    elif cmd=='audit':
        audit()
    else:
        worker(cmd,int(sys.argv[2]))

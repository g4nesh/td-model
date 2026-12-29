"""Run the locked benchmark on two accelerators, without provider power controls."""
from __future__ import annotations

import argparse
import fcntl
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
import traceback

from scripts import scale_plan as plan
from scripts.scale_plan import ROOT, TIERS, kernel, policy, books, read, check, file_sha, write_json
from tdmodel.horizon_collect import now

BINDINGS = ('scripts/scale_queue.py','docs/scale-search.md','catalog/scale-text-20261229/sources.json',
            'configs/branch_smoke.json',str(plan.PRIOR),plan.HISTORY,plan.WEIGHTS)
QWEN = Path('/workspace/q32')
ITEMS = {key:c for tier in TIERS for key,c in plan.contexts(tier).items()}


def lock(source):
    old = read(plan.PRIOR)
    sources = {**plan.check_sources(), **{f:file_sha(f) for f in BINDINGS}}
    check(old['revision'] == policy.lm.REV == read(plan.WEIGHTS)['revision'], 'Qwen revision')
    return dict(source=source, sources=sources, previous=old['source'], policies=list(policy.METHODS),
                items=ITEMS, targets=policy.FULL*6, usd_per_second=4.39/7200,
                model=policy.lm.MODEL, revision=policy.lm.REV)


def freeze():
    ROOT.mkdir(parents=True,exist_ok=True)
    source = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    frozen = lock(source)
    paths = [k for k in frozen['sources'] if not k.startswith('runs/')]
    subprocess.run(['git','diff','--exit-code','HEAD','--',*paths],check=True)
    subprocess.run(['git','ls-files','--error-unmatch','--',*paths],stdout=subprocess.DEVNULL,check=True)
    write_json(ROOT/'freeze.json',frozen)
    print('Freeze',file_sha(ROOT/'freeze.json'),len(ITEMS),len(policy.METHODS))


def verify():
    frozen = read(ROOT/'freeze.json')
    check(frozen == lock(frozen['source']), 'Source or plan drift')
    return file_sha(ROOT/'freeze.json')


def precheck():
    sources = plan.check_sources()
    checks = {}
    for width in (320,1152,2432):
        for j,(wd,b,opt) in enumerate(policy.JOBS):
            ref = None
            for g in (0,1):
                path = ROOT/'profile'/str(g)/f'{width}-{j}.json'
                r = read(path)
                check(r['sources']==sources and r['runtime']['gpu']==str(g) and r['atol']==r['rtol']==0
                      and r['status']=='passed' and r['profile_validation'] < 5.55 and
                      r['row']==dict(width=width,wd=wd,batch=b,optimizer=opt,lr=.00062,
                                     schedule='cosine',steps=policy.FULL//(64*b)) and
                      r['projected_fit_s']>0, 'Invalid preflight')
                check(ref is None or ref==r['profile_validation'], 'Device mismatch')
                ref = r['profile_validation']
                checks[str(path)]=file_sha(path)
    return checks


def ensure(path, value):
    if not path.exists():
        write_json(path,value)
    check(read(path)==value, f'Changed binding {path}')


def load_curve(c, i, deploy, binding):
    row = plan.recipe(c,i,deploy)
    path = ROOT/'curves'/(row['run_id']+'.json')
    rec = read(path)
    check(rec['row']==row and rec['binding']==binding and rec['status']=='completed'
          and rec['runtime']['gpu']==str(c['gpu']) and rec['targets']==policy.FULL
          and rec['updates']==row['steps'] and len(rec['state_sha256'])==64
          and rec['grid']==[row['steps']*k//20 for k in range(21)]
          and all(len(rec[k])==21 and all(math.isfinite(v) and v>0 for v in rec[k])
                  for k in ('seconds','train','validation'))
          and all(x<y for x,y in zip(rec['seconds'],rec['seconds'][1:]))
          and ('test' in rec)==deploy, 'Bad curve '+row['run_id'])
    if deploy:
        check(rec['test']==rec['test_sum']/rec['test_targets'] and math.isfinite(rec['test'])
              and rec['test_sha256']==books.SOURCES[c['dataset']]['splits'][2], 'Bad test')
    if 'checkpoint_sha256' in rec:
        check(file_sha(path.with_suffix('.pt'))==rec['checkpoint_sha256'], 'Bad checkpoint')
    return rec


def train(c, ids, deploy, binding, save_id=None):
    data, meta = books.load_subset(c)
    test = books.load_test(c['dataset']) if deploy else None
    for i in ids:
        row = plan.recipe(c,i,deploy)
        path = ROOT/'curves'/(row['run_id']+'.json')
        if not path.exists():
            write_json(path.with_suffix('.start.json'),dict(row=row,binding=binding,started=now()))
            save = path.with_suffix('.pt') if i==save_id else None
            result = kernel.fit(row,data,test, state_path=save)
            write_json(path,dict(row=row,binding=binding,completed=now(),**result))
        rec = load_curve(c,i,deploy,binding)
        check(all(rec['config']['data']['sha256'][s]==meta[s]['sha256'] for s in data),'Input mismatch')
        print(now(), row['run_id'], round(rec['elapsed_s'],2), flush=True)


def replay(c, bank, selector, gpu, llm=None):
    path = ROOT/'actions'/(c['key']+'.json')
    def receipt(q):
        d = read(ROOT/'agent'/str(gpu)/(policy.lm.digest(q)+'.json'))
        check(d['gpu']==gpu and d['revision']==policy.lm.REV and d['model']==policy.lm.MODEL and
              d['weights']==file_sha(ROOT/'weights.json') and d['source']==file_sha(policy.lm.__file__),
              'Inference drift')
        return d
    if llm is not None and not path.exists():
        actions = {name:policy.decide(name,c,c['configs'],bank,selector,llm) for name in policy.METHODS}
        write_json(path,actions)
    actions = read(path)
    check(set(actions)==set(policy.METHODS),'Missing policy')
    for k,a in actions.items():
        policy.decide(k,c,c['configs'],bank,selector,receipt,a)
    return actions


def worker(phase,gpu):
    check(os.environ.get('CUDA_VISIBLE_DEVICES')==str(gpu),'Wrong GPU')
    binding = verify()
    if phase=='select':
        selector=policy.frozen.build(read(plan.HISTORY))
        llm=policy.lm.Qwen(ROOT,QWEN,gpu)
    if phase=='deploy':
        sealed=read(ROOT/'sealed.json')
        check(sealed['binding']==binding,'Wrong binding')
        binding=file_sha(ROOT/'sealed.json')
    for key,c in ITEMS.items():
        if c['gpu']!=gpu:
            continue
        if phase=='search':
            ids=list(range(12))
            random.Random(c['seed']+c['train_bytes']).shuffle(ids)
            train(c,ids,False,binding)
        elif phase=='select':
            bank=[load_curve(c,i,False,binding) for i in range(12)]
            replay(c,bank,selector,gpu,llm)
            print(now(),key,'selected',flush=True)
        elif phase=='deploy':
            choices=sealed['choices'][key]
            first=next(iter(plan.contexts(c['tier'])))==key
            train(c,sorted(set(choices.values())),True,binding,choices['reuse_32'] if first else None)
        else:
            raise ValueError(phase)


def seal():
    binding=verify()
    selector=policy.frozen.build(read(plan.HISTORY))
    choices, hashes = {}, {}
    for key,c in ITEMS.items():
        bank=[load_curve(c,i,False,binding) for i in range(12)]
        acts=replay(c,bank,selector,c['gpu'])
        choices[key]={n:r['choice'] for n,r in acts.items()}
        hashes[key]=policy.lm.digest([bank,acts])
    ensure(ROOT/'sealed.json',dict(binding=binding,choices=choices,hashes=hashes,
                                   profiles=precheck(),weights=file_sha(ROOT/'weights.json')))
    return file_sha(ROOT/'sealed.json')


def audit():
    binding=seal()
    choices=read(ROOT/'sealed.json')['choices']
    deployments={}
    for key,c in ITEMS.items():
        deployments[key]={str(i):policy.lm.digest(load_curve(c,i,True,binding))
                          for i in sorted(set(choices[key].values()))}
    ensure(ROOT/'verified.json',dict(sealed=binding,deployments=deployments))


def launch():
    with (ROOT/'queue.lock').open('a') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        verify()
        check(shutil.disk_usage(ROOT).free>3_000_000_000,'Storage reserve')
        for b in books.CORPORA:
            books.audit_dataset(b)
        ensure(ROOT/'weights.json',read(plan.WEIGHTS))
        ensure(ROOT/'profiles.json',precheck())
        for d in ('actions','curves','logs'):
            (ROOT/d).mkdir(exist_ok=True)
        tag=str(time.time_ns())
        with (ROOT/'logs'/f'gpu-{tag}.csv').open('x') as out:
            sampler=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,index,utilization.gpu,memory.used',
                                     '--format=csv,noheader,nounits','-l','10'],stdout=out)
            try:
                for phase in ('search','select','deploy'):
                    if phase=='deploy':
                        print(now(),'sealed',seal(),flush=True)
                    if (ROOT/f'{phase}.done.json').exists():
                        continue
                    print(now(),phase,flush=True)
                    jobs=[]
                    for g in (0,1):
                        with (ROOT/'logs'/f'{phase}-{g}-{tag}.log').open('x') as log:
                            jobs.append(subprocess.Popen([sys.executable,'-B','-u','-m','scripts.scale_queue',phase,str(g)],
                                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g)),stdout=log,stderr=subprocess.STDOUT,
                                pass_fds=(lease.fileno(),)))
                    while any(j.poll() is None for j in jobs):
                        if any(j.poll() not in (None,0) for j in jobs):
                            print(now(),'worker failure, allowing sibling to finish',flush=True)
                            break
                        time.sleep(3)
                    codes=[j.wait() for j in jobs]
                    check(codes==[0,0],f'Inspect {phase} failures {codes}')
                    write_json(ROOT/f'{phase}.done.json',dict(completed=now(),codes=codes))
                audit()
                print(now(),'verified',flush=True)
            finally:
                sampler.terminate()
                sampler.wait()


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

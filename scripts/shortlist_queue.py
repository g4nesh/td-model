"""Live, preregistered three-fit search with sealed evaluation and offline replay."""
from __future__ import annotations

import fcntl
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

from scripts import shortlist_fit as engine, shortlist_profile as profile, shortlist_text as books
from scripts import shortlist_policy as policy, shortlist_lm as agent, scale_queue as q
from scripts.scale_plan import kernel, read, check, file_sha, write_json
from tdmodel.horizon_collect import now

ROOT, lm, FULL = profile.ROOT, agent.lm, policy.FULL
EXTRA = ('scripts/shortlist_analysis.py', 'scripts/shortlist_policy.py', 'scripts/shortlist_lm.py', 'scripts/shortlist_queue.py',
         'scripts/shortlist_text.py', 'scripts/regret_estimators.py', 'scripts/scale_queue.py',
         'docs/shortlist-search.md', 'catalog/shortlist-text-20261230/sources.json',
         str(policy.prior.MODEL), str(q.plan.PRIOR), q.plan.HISTORY, q.plan.WEIGHTS)
PRICE = 4.39/7200
LM_ARMS = ('qwen3', 'qwen_plan3', 'qwen6', 'qwen_plan6')
PHASES = ('propose', 'search', 'select', 'deploy')


def contexts():
    items = {}
    for b, book in enumerate(books.CORPORA):
        cfg = policy.prior.configs(False, 0)
        rates = [round(.000285 * (12.6 ** (i/11)), 8) for i in range(12)]
        random.Random(461000+b).shuffle(rates)
        novel = [dict(cfg[i], lr=lr) for j in policy.GROUPS
                 for i, lr in enumerate(sorted(rates[j:j+4]))]
        size = books.TRAIN_BYTES[b % 3]
        for k, (tier, menu) in enumerate((('rates',cfg), ('novel',novel),
                                         ('agent',policy.prior.configs(True,b%3)))):
            width = 1152 if tier == 'agent' else 320
            for rep in range(2):
                key = f'{tier}-{book}-{rep}'
                seed = 973000+2*b+rep
                items[key] = dict(key=key, dataset=book, tier=tier, width=width,
                                  parameters=kernel.parameters(width), seed=seed,
                                  deploy_seeds=[seed+10000*j for j in (1,2,3)],
                                  train_bytes=size, configs=menu, gpu=(b+rep+k)%2,
                                  cap=360 if width==320 else 1200)
    check(len(items)==72 and sum(c['gpu'] for c in items.values())==36, 'Wrong task count')
    return items


ITEMS = contexts()


def live_names(c):
    names = ['plan3','reuse6','plan2','gp6','live48' if c['tier']=='agent' else 'live3']
    random.Random(c['seed']+sum(map(ord,c['tier']))).shuffle(names)
    return names


def lock(source):
    refs = [k for k in read(q.plan.PRIOR)['sha256'] if k.endswith('.py')]
    sources = {**q.plan.check_sources(), **{p:file_sha(p) for p in (*refs,*profile.CODE,*EXTRA)}}
    check(read(q.plan.WEIGHTS)['revision']==lm.REV, 'Wrong Qwen')
    return dict(source=source, sources=sources, items=ITEMS, agents=list(LM_ARMS),
                budgets=policy.BUDGETS, model=lm.MODEL, revision=lm.REV, price=PRICE,
                live={k:live_names(c) for k,c in ITEMS.items()}, targets_per_fit=FULL)


def verify():
    f = read(ROOT/'freeze.json')
    check(lock(f['source'])==f, 'Source or protocol drift')
    return file_sha(ROOT/'freeze.json')


def freeze():
    ROOT.mkdir(parents=True,exist_ok=True)
    f = lock(subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    paths = [k for k in f['sources'] if not k.startswith('runs/')]
    subprocess.run(['git','diff','--exit-code','HEAD','--',*paths],check=True)
    subprocess.run(['git','ls-files','--error-unmatch','--',*paths],stdout=subprocess.DEVNULL,check=True)
    q.ensure(ROOT/'freeze.json',f)
    print(verify(),len(ITEMS))


def call_for(gpu):
    def receipt(query):
        d = read(ROOT/'agent'/str(gpu)/(lm.digest(query)+'.json'))
        check(d['query']==query and d['gpu']==gpu and d['revision']==lm.REV and d['model']==lm.MODEL
              and d['weights']==file_sha(ROOT/'weights.json') and d['source']==file_sha(lm.__file__),
              'Inference receipt drift')
        return d
    return receipt


def menu(c, llm=None):
    if c['tier']!='agent':
        return c, None
    path = ROOT/'proposals'/(c['key']+'.json')
    if llm is not None and not path.exists():
        write_json(path,agent.propose(c,llm))
    p = agent.propose(c,call_for(c['gpu']),replay=read(path))
    return dict(c,configs=p['configs']), p


def validate(rec, row, c, pct, meta, deploy=False):
    n = pct//5+1
    check(rec['status']==('completed' if pct==100 else 'paused') and rec['row']==row
          and rec['runtime']['gpu']==str(c['gpu']) and rec['targets']==FULL*pct//100
          and rec['updates']==row['steps']*pct//100 and rec['grid']==[row['steps']*j//20 for j in range(n)]
          and all(len(rec[k])==n and all(math.isfinite(v) and v>0 for v in rec[k])
                  for k in ('train','validation','seconds'))
          and all(a<b for a,b in zip(rec['seconds'],rec['seconds'][1:]))
          and all(rec['config']['data']['sha256'][s]==meta[s]['sha256'] for s in ('train','validation'))
          and (pct!=100 or len(rec['state_sha256'])==64) and ('test' in rec)==deploy
          and sum(s['targets'] for s in rec['segments'])==rec['targets']
          and 0<rec['seconds'][-1]<=rec['elapsed_s'] and rec['cuda_s']>0, 'Bad fit '+row['run_id'])
    if deploy:
        check(rec['test']==rec['test_sum']/rec['test_targets'] and math.isfinite(rec['test'])
              and rec['test_sha256']==books.SOURCES[c['dataset']]['splits'][2], 'Test drift')


def trace(rec,pct):
    d = {k:[round(x,5) for x in rec[k][:pct//5+1]] for k in ('train','validation')}
    if pct==100:
        d['validation'][-1] = rec['validation'][-1]
    return d


def numeric(name,c,prop,acquire,*,replay=None,live=False):
    # A live arm owns its candidates, even if a competing arm picked the same ones.
    seen, log, records = [0]*12, [], {}
    started = time.perf_counter()
    waiting = 0.
    def peek(i,pct):
        nonlocal waiting
        tick = time.perf_counter()
        r = records[i] = acquire(i,pct)
        waiting += time.perf_counter()-tick
        obs = trace(r,pct)
        seen[i] = pct
        log.append([i,pct,lm.digest(obs)])
        return obs
    choice = policy.decide(name,c,peek)
    elapsed = time.perf_counter()-started
    shared = prop or {}
    train = sum(records[i]['seconds'][pct//5] for i,pct in enumerate(seen) if pct)
    model = shared.get('model_s',0.)
    number = elapsed-waiting+shared.get('numeric_s',0.)
    if live:
        # Charge the whole in-process search, including hashing and promotion overhead.
        train = waiting
    if replay is not None:
        number = replay['numeric_s']
        if live:
            train = replay['training_s']
            check(train>=sum(r['elapsed_s'] for r in records.values()),'Missing live work')
    check(0<=number<math.inf and 0<train<math.inf and seen[choice]==100,'Bad search charge')
    a = dict(name=name, choice=choice, validation=records[choice]['validation'][-1],
             seen=seen, observations=log, targets=sum(seen)*FULL//100,
             updates=sum(pct*FULL//(6400*cfg['batch']) for pct,cfg in zip(seen,c['configs'])),
             numeric_s=number, training_s=train, model_s=model, seconds=train+number+model,
             input_tokens=shared.get('input_tokens',0),output_tokens=shared.get('output_tokens',0),
             calls=shared.get('calls',[]))
    if replay is not None:
        check(a==replay, 'Decision drift '+name)
    return a


def contest(c, prop, binding, run=False):
    folder = ROOT/'search'/c['key']
    if run:
        folder.mkdir(parents=True,exist_ok=True)
    data, meta = books.load_subset(c)
    bank, acts, hashes = [None]*12, {}, {}
    rows = [q.plan.recipe(c,i) for i in range(12)]
    for name in live_names(c):
        path = folder/(name+'.json')
        if run and not path.exists():
            sessions, traces = {}, {}
            def obtain(i,pct):
                if i not in sessions:
                    sessions[i] = engine.Live(rows[i],data)
                traces[str(i)] = r = sessions[i].advance(pct)
                if pct==100:
                    sessions[i].close()
                return r
            write_json(folder/f'{name}-{time.time_ns()}.start.json',dict(start=now(),binding=binding))
            try:
                a = numeric(name,c,prop,obtain,live=True)
            finally:
                for s in sessions.values():
                    s.close()
            write_json(path,dict(binding=binding,act=a,records=traces,completed=now()))
            print(now(),c['key'],name,round(a['seconds'],2),flush=True)
        entry = read(path)
        a, traces = entry['act'], entry['records']
        check(entry['binding']==binding and set(traces)=={str(i) for i,v in enumerate(a['seen']) if v},
              'Live cohort mismatch')
        for index,r in traces.items():
            i = int(index)
            validate(r,rows[i],c,a['seen'][i],meta)
            if a['seen'][i]==100 and bank[i] is None:
                bank[i] = r
        acts[name] = numeric(name,c,prop,lambda i,p:traces[str(i)],replay=a,live=True)
        hashes[path.name] = file_sha(path)
    # Complete only missing bank entries for the extra replay controls.
    for i,r in enumerate(bank):
        if r is None:
            path = folder/f'bank{i}.json'
            if run and not path.exists():
                write_json(folder/f'bank{i}-{time.time_ns()}.start.json',dict(start=now(),binding=binding))
                write_json(path,dict(binding=binding,started=now(),**engine.fit(rows[i],data)))
            bank[i] = read(path)
            check(bank[i]['binding']==binding,'Bank binding')
            validate(bank[i],rows[i],c,100,meta)
            hashes[path.name] = file_sha(path)
    for name in acts:
        for index,rec in read(folder/(name+'.json'))['records'].items():
            full = bank[int(index)]
            check(all(rec[f]==full[f][:len(rec[f])] for f in ('train','validation'))
                  and (rec['status']=='paused' or rec['state_sha256']==full['state_sha256']),
                  'Repeated prefix or state differs '+c['key']+' '+name+' '+index)
    return acts,bank,hashes


def decide(c,prop,binding,llm=None):
    acts,bank,hashes = contest(c,prop,binding)
    path = ROOT/'actions'/(c['key']+'.json')
    def choices(infer,stored):
        result = dict(acts)
        for name in policy.names(c):
            if name not in result:
                result[name] = numeric(name,c,prop,lambda i,p:bank[i],replay=stored.get(name))
        for name in LM_ARMS:
            costs = (lambda:policy.costs(c)) if '_plan' in name else None
            result[name] = agent.decide(c,c['configs'],bank,infer,int(name[-1]),costs,prop,
                                        stored.get(name),name=name)
        return result
    if llm is not None and not path.exists():
        write_json(path,choices(llm,{}))
    a = read(path)
    check(a==choices(call_for(c['gpu']),a), 'Unverified decisions')
    for name,v in a.items():
        budget = policy.BUDGETS[name] if name in policy.BUDGETS else int(name[-1])
        check(v['targets']==round(budget*FULL)==v['updates']*c['configs'][0]['batch']*64
              and v['seen'][v['choice']]==100 and v['validation']==bank[v['choice']]['validation'][-1],
              'Incomplete allocation')
    return a,lm.digest([c,prop,hashes,a])


def deploy(c,choices,sealed,run=False):
    data,meta = books.load_subset(c)
    test = books.load_test(c['dataset']) if run else None
    result = {}
    for i in sorted(set(choices.values())):
        for seed in c['deploy_seeds']:
            row = q.plan.recipe(dict(c,deploy_seed=seed),i,True)
            row['run_id'] += f'-{seed}'
            path = ROOT/'deploy'/(row['run_id']+'.json')
            save = c['key']==next(iter(ITEMS)) and i==choices['plan3'] and seed==c['deploy_seeds'][0]
            if run and not path.exists():
                write_json(path.with_suffix(f'.{time.time_ns()}.start.json'),dict(start=now(),row=row,binding=sealed))
                receipt = engine.fit(row,data,test=test,state_path=path.with_suffix('.pt') if save else None)
                write_json(path,dict(binding=sealed,completed=now(),**receipt))
                print(now(),row['run_id'],round(receipt['elapsed_s'],2),flush=True)
            rec = read(path)
            check(rec['binding']==sealed,'Test binding')
            validate(rec,row,c,100,meta,True)
            if save:
                check(file_sha(path.with_suffix('.pt'))==rec['checkpoint_sha256'],'Bad deployment state')
            result[i,seed] = rec
    return result


def seal():
    binding = verify()
    choices,hashes = {},{}
    for k,row in ITEMS.items():
        c,prop = menu(row)
        acts,hashes[k] = decide(c,prop,binding)
        choices[k] = {name:v['choice'] for name,v in acts.items()}
    calls = {str(p):file_sha(p) for p in sorted((ROOT/'agent').glob('*/*.json'))}
    q.ensure(ROOT/'sealed.json',dict(binding=binding,choices=choices,hashes=hashes,calls=calls,
             profiles=profile.verify(),weights=file_sha(ROOT/'weights.json')))
    return file_sha(ROOT/'sealed.json')


def audit():
    sealed = seal()
    choices = read(ROOT/'sealed.json')['choices']
    hashes = {}
    for k,row in ITEMS.items():
        c,_ = menu(row)
        hashes[k] = {r['row']['run_id']:lm.digest(r) for r in deploy(c,choices[k],sealed).values()}
    q.ensure(ROOT/'verified.json',dict(sealed=sealed,deployments=hashes))
    print('Verified',len(hashes),'searches',sum(map(len,hashes.values())),'deployments',flush=True)


def worker(phase,gpu):
    check(os.environ['CUDA_VISIBLE_DEVICES']==str(gpu), 'Unexpected GPU')
    binding = verify()
    profile.verify()
    if phase in ('propose','select'):
        llm = lm.Qwen(ROOT,q.QWEN,gpu)
    if phase=='deploy':
        locked = read(ROOT/'sealed.json')
        check(locked['binding']==binding, 'Bad selection digest')
        sealed = file_sha(ROOT/'sealed.json')
    for k,row in ITEMS.items():
        if row['gpu']!=gpu:
            continue
        c,prop = menu(row,llm if phase=='propose' else None)
        if phase=='search':
            contest(c,prop,binding,True)
        elif phase=='select':
            decide(c,prop,binding,llm)
        elif phase=='deploy':
            deploy(c,locked['choices'][k],sealed,True)
        print(now(),k,phase,'done',flush=True)


def launch():
    print(now(),verify(),profile.verify(),flush=True)
    for b in books.CORPORA:
        books.audit_dataset(b)
    with (ROOT/'queue.lock').open('a') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check(shutil.disk_usage(ROOT).free>2_000_000_000,'Need space for receipts')
        weights = read('qwen-receipt.json')
        check(weights['sha256']==read(q.plan.WEIGHTS)['sha256'],'Qwen digest drift')
        q.ensure(ROOT/'weights.json',weights)
        for d in ('proposals','actions','search','deploy','logs'):
            (ROOT/d).mkdir(exist_ok=True)
        tag = str(time.time_ns())
        with (ROOT/'logs'/f'gpu-{tag}.csv').open('x') as out:
            sampler = subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw',
                                        '--format=csv,noheader,nounits','-l','10'],stdout=out)
            try:
                for phase in PHASES:
                    if phase=='deploy':
                        print(now(),'sealed',seal(),flush=True)
                    if (ROOT/f'{phase}.done.json').exists():
                        continue
                    print(now(),phase,flush=True)
                    jobs = []
                    for gpu in (0,1):
                        with (ROOT/'logs'/f'{phase}-{gpu}-{tag}.log').open('x') as log:
                            jobs.append(subprocess.Popen([sys.executable,'-B','-u','-m','scripts.shortlist_queue',phase,str(gpu)],
                                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),CUBLAS_WORKSPACE_CONFIG=':4096:8',
                                         OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2'),
                                stdout=log,stderr=subprocess.STDOUT,pass_fds=(lease.fileno(),)))
                    codes = [j.wait() for j in jobs]
                    check(codes==[0,0],f'Inspect {phase} failures {codes}')
                    write_json(ROOT/f'{phase}.done.json',dict(completed=now(),codes=codes))
                audit()
                print(now(),'verified',flush=True)
            finally:
                sampler.terminate()
                sampler.wait()


if __name__=='__main__':
    cmd = sys.argv[1]
    if cmd in ('freeze','launch','audit'):
        {'freeze':freeze,'launch':launch,'audit':audit}[cmd]()
    else:
        check(cmd in PHASES,'Invalid phase')
        worker(cmd,int(sys.argv[2]))

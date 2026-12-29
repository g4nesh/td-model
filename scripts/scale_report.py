"""Derive per-search costs from the sealed measurements and replayable policy ledger.

Run from the repository root under the same pinned source. The default
check requires only the decision ledger, not a torch installation.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
from io import StringIO
import json
from pathlib import Path
from statistics import fmean, median

import numpy as np

from scripts import scale_queue as scale, factor_queue as factor
from scripts.scale_plan import read, check, file_sha, policy

OUT = Path('reports/scale-2026-12-29')
TIERS = (*scale.TIERS,'factor')
REFS = ('qwen','qwen_direct','balanced_grid','gp_ei','successive_halving','hyperband',
        'random','early','blend50','reuse_32','grid','fixed_blend50','fixed_reuse_32',
        'fixed_qwen','qwen_both','two_low','rp_local','reversal_split')
COST = 4.39/7200
NUM = ('targets','updates','input_tokens','output_tokens','tokens','training_s','numeric_s',
       'model_s','search_s','test_s','deploy_s','total_s','usd','test','regret','hit',
       'completed','started','over_search','over_deploy')


def rows_for(module):
    module.audit()
    root = module.ROOT
    sealed = read(root/'sealed.json')
    binding = file_sha(root/'sealed.json')
    main = module == scale
    load = scale.load_curve if main else factor.load
    for key,c in module.ITEMS.items():
        bank=[load(c,i,False,sealed['binding']) for i in range(len(c['configs']))]
        val=[r['validation'][-1] for r in bank]
        train,meta=module.books.load_subset(c)
        # The fit stores the test digest and score denominator. Derive the
        # denominator independently from the held-out corpus after sealing.
        test_size=len(module.books.load_test(c['dataset']))
        acts=read(root/'actions'/(key+'.json'))
        deployed={i:load(c,i,True,binding) for i in sorted(set(sealed['choices'][key].values()))}
        for r in [*bank,*deployed.values()]:
            row=r['row']
            cfg=r['config']
            opt=cfg['optimizer']
            check(opt['name']==row['optimizer'] and opt['learning_rate']==row['lr']
                  and opt['weight_decay']==row['wd'] and cfg['training']['batch_size']==row['batch']
                  and cfg['training']['steps']==row['steps'] and cfg['model']['parameters']==c['parameters']
                  and r['runtime']['training_forward']=='bf16','Recipe drift')
            if 'test' in r:
                check(r['test_targets']==((test_size-1)//64)*64,'Incomplete scoring')

            check(all(r['config']['data']['sha256'][k]==meta[k]['sha256'] for k in train),
                  'Curve does not match input bytes')
        for name,a in acts.items():
            i=a['choice']
            check(i==sealed['choices'][key][name] and c['seed']!=c['deploy_seed'],'Bad selection')
            r=deployed[i]
            duration=r['seconds'][-1]+r['test_s']
            draws=[read(root/'agent'/str(c['gpu'])/(x+'.json')) for x in a['calls']]
            search=sum(b['seconds'][v//5] for v,b in zip(a['seen'],bank,strict=True) if v)
            check(abs(a['training_s']-search)<1e-8 and
                  abs(a['seconds']-search-a['numeric_s']-sum(d['elapsed_s'] for d in draws))<1e-8 and
                  all(sum(d[k] for d in draws)==a[k] for k in ('input_tokens','output_tokens')),
                  'Charges disagree')
            total=a['seconds']+duration
            yield dict(key=key,tier=c['tier'],dataset=c['dataset'],parameters=c['parameters'],
                       train_bytes=c['train_bytes'],seed=c['seed'],deploy_seed=c['deploy_seed'],
                       policy=name,choice=i,**c['configs'][i],**{k:a[k] for k in (
                           'targets','updates','input_tokens','output_tokens','training_s','numeric_s','model_s')},
                       calls=len(draws),tokens=a['input_tokens']+a['output_tokens'],
                       search_s=a['seconds'],test_s=r['test_s'],deploy_s=duration,total_s=total,
                       usd=COST*total,validation=val[i],test=r['test'],regret=val[i]-min(val),
                       hit=int(val[i]==min(val)),completed=a['seen'].count(100),
                       started=sum(v>0 for v in a['seen']),over_search=int(a['seconds']>c['cap']),
                       over_deploy=int(duration>c['reserve']))


def timing(root):
    logs=sorted((root/'logs').glob('gpu-*.csv'))
    samples={0:[],1:[]}
    for log in logs:
        for row in csv.reader(log.read_text().splitlines(),skipinitialspace=True):
            timestamp,gpu,usage,mem=row
            samples[int(gpu)].append((int(usage),int(mem)))
    begin=min(datetime.fromisoformat(read(path)['started']) for path in (root/'curves').glob('*.start.json'))
    end=datetime.fromisoformat(read(root/'deploy.done.json')['completed'])
    duration=(end-begin).total_seconds()
    fits=list((root/'curves').glob('*.start.json'))
    agent=list((root/'agent').glob('*/*.json'))
    queries=[p for p in agent if not p.name.startswith('startup-')]
    check(len(fits)==len([f for f in (root/'curves').glob('*.json') if not f.name.endswith('.start.json')]),
          'Unclosed attempts')
    check(all(read(root/(phase+'.done.json'))['codes']==[0,0] for phase in ('search','select','deploy')),
          'GPU phase failure')
    check(read(root/'weights.json')==read(scale.plan.WEIGHTS),'Qwen receipt mismatch')
    check(len(list((root/'curves').glob('*.pt')))==(4 if root==scale.ROOT else 1),'Checkpoint count')
    selected=datetime.fromisoformat(read(root/'select.done.json')['completed'])
    for path in fits:
        attempt=read(path)
        if attempt['row']['run_id'].rsplit('-',1)[-1].startswith('d'):
            check(datetime.fromisoformat(attempt['started'])>=selected,'Deployment before selection')
    calls={}
    for gpu in (0,1):
        starts=[read(p) for p in (root/'agent'/str(gpu)).glob('startup-*.json')]
        check(len(starts)==1 and starts[0]['gpu']==gpu,'Missing model startup receipt')
        for path in (p for p in queries if p.parent.name==str(gpu)):
            d=read(path)
            check(policy.lm.digest(d['query'])==path.stem and all(d[k]==starts[0][k] for k in
                   ('gpu','revision','weights','source','model','torch','transformers')), 'Bad prompt receipt')
            calls[str(path.relative_to(root))]=file_sha(path)
    return dict(inference_receipts_sha256=policy.lm.digest(calls),first_fit=begin.isoformat(),deploy_done=end.isoformat(),seconds=duration,
                pod_usd=2*COST*duration,attempts=len(fits),calls=len(queries),
                tokens=sum(read(path)['input_tokens']+read(path)['output_tokens'] for path in queries),
                sha256=file_sha(root/'verified.json'),
                utilization={str(gpu):dict(n=len(v),mean=fmean(x for x,_ in v),median=median(x for x,_ in v),
                                             peak_MiB=max(y for _,y in v))
                             for gpu,v in samples.items()})


def ledger(rows):
    stream=StringIO()
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def parse(path):
    integers={'parameters','train_bytes','seed','deploy_seed','choice','batch','targets','updates',
              'input_tokens','output_tokens','calls','tokens','hit','completed','started',
              'over_search','over_deploy'}
    strings={'key','tier','dataset','policy','optimizer'}
    with path.open() as f:
        return [{k:(v if k in strings else int(v) if k in integers else float(v)) for k,v in row.items()}
                for row in csv.DictReader(f)]


def paired(a,b):
    check(a.keys()==b.keys(),'Unmatched books')
    delta={k:a[k]-b[k] for k in sorted(a)}
    values=list(delta.values())
    samples=np.random.default_rng(122931).choice(values,(20000,len(values))).mean(axis=1)
    return dict(delta=fmean(values),by_book=delta,wins=sum(x<0 for x in values),ties=values.count(0.),
                losses=sum(x>0 for x in values),
                descriptive95=np.quantile(samples,[.025,.975]).tolist())


def aggregate(group):
    methods=sorted(set(r['policy'] for r in group))
    books=sorted(set(r['dataset'] for r in group))
    means={}
    for name in methods:
        sub=[r for r in group if r['policy']==name]
        by_book={b:[r for r in sub if r['dataset']==b] for b in books}
        means[name]=dict(mean={k:fmean(fmean(r[k] for r in values) for values in by_book.values()) for k in NUM},
                         test_by_book={b:fmean(r['test'] for r in v) for b,v in by_book.items()},
                         count=len(sub),hits=sum(r['hit'] for r in sub),
                         overruns=sum(max(r['over_search'],r['over_deploy']) for r in sub))
    for name in ('reuse_32','blend50','fixed_reuse_32','fixed_blend50'):
        if name not in methods:
            continue
        src=means[name]
        src['contrasts']={k:paired(src['test_by_book'],means[k]['test_by_book'])
                          for k in REFS if k!=name and k in methods}
    return means


def validate(rows):
    lookup={}
    for r in rows:
        key=r['key']
        name=r['policy']
        check((key,name) not in lookup,'Duplicate decision')
        lookup[key,name]=r
        check(r['targets']==6*policy.FULL and r['seed']!=r['deploy_seed'] and
              r['tokens']==r['input_tokens']+r['output_tokens'] and r['calls']==r['output_tokens']
              and r['test']>0 and r['regret']>=0 and r['hit']==int(r['regret']==0) and
              abs(r['search_s']+r['deploy_s']-r['total_s']) < 1e-8 and
              abs(r['usd']-COST*r['total_s']) < 1e-10,'Invalid ledger')
    expected=set()
    for mod in (scale,factor):
        for key,c in mod.ITEMS.items():
            seen={}
            for name in mod.policy.METHODS:
                expected.add((key,name))
                r=lookup[key,name]
                i=r['choice']
                check(0<=i<len(c['configs']) and all(c[k]==r[k] for k in
                      ('seed','deploy_seed','dataset','tier','train_bytes','parameters')) and
                      all(r[k]==v for k,v in c['configs'][i].items()) and
                      r['over_search']==int(r['search_s']>c['cap']) and
                      r['over_deploy']==int(r['deploy_s']>c['reserve']), 'Changed context')
                result=r['validation'],r['test'],r['deploy_s']
                check(seen.setdefault(i,result)==result,'Reused deployment mismatch')
    check(set(lookup)==expected,'Incomplete ledger')


def analyze(rows):
    validate(rows)
    result={}
    panels={}
    for tier in TIERS:
        group=[r for r in rows if r['tier']==tier]
        result[tier]={s:aggregate([r for r in group if s=='all' or r['train_bytes']==int(s)])
                      for s in ('all','60000','180000')}
        # Identical two works, two text sizes, first seed only for width contrasts.
        if tier!='factor':
            matched=[r for r in group if r['seed'] in (910000,910002)]
            check(len(matched)==4*len(scale.policy.METHODS),'Unpaired scale comparison')
            panels[tier]=aggregate(matched)
    return dict(tiers=result,matched=panels,contexts=len(set(r['key'] for r in rows)),decisions=len(rows),
                search_fits=sum(len(c['configs']) for m in (scale,factor) for c in m.ITEMS.values()),
                deploy_fits=len({(r['key'],r['choice']) for r in rows}),
                search_over=sum(r['over_search'] for r in rows),deploy_over=sum(r['over_deploy'] for r in rows))


def compact(summary):
    rows=[]
    for tier,panel in summary['tiers'].items():
        for name,entry in panel['all'].items():
            rows.append(dict(tier=tier,policy=name,n=entry['count'],**entry['mean'],
                             test60=panel['60000'][name]['mean']['test'],
                             test180=panel['180000'][name]['mean']['test']))
    return ledger(rows)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--write',action='store_true')
    ap.add_argument('--raw',action='store_true')
    args=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    dest=OUT/'decisions.csv'
    if args.write or args.raw:
        rows=[r for mod in (scale,factor) for r in rows_for(mod)]
        summary=analyze(rows)
        timing_data={m.ROOT.name:timing(m.ROOT) for m in (scale,factor)}
        for m in (scale,factor):
            t=timing_data[m.ROOT.name]
            check(t['attempts']==sum(len(c['configs']) for c in m.ITEMS.values())+
                  len({(r['key'],r['choice']) for r in rows if r['key'] in m.ITEMS}),'Unaccounted fit')
        payloads={dest:ledger(rows),OUT/'timing.json':json.dumps(timing_data,indent=2,sort_keys=True)+'\n'}
        for path,contents in payloads.items():
            if args.write and not path.exists():
                path.write_text(contents)
            check(path.read_text()==contents,'Raw data drift')
    summary=analyze(parse(dest))
    summary['ledger_sha256']=file_sha(dest)
    payloads={OUT/'summary.json':json.dumps(summary,allow_nan=False,indent=2,sort_keys=True)+'\n',
              OUT/'methods.csv':compact(summary)}
    for path,contents in payloads.items():
        if args.write and not path.exists():
            path.write_text(contents)
        check(path.read_text()==contents,'Report drift')
    print({k:v for k,v in summary.items() if k not in ('tiers','matched')})


if __name__=='__main__':
    main()

"""Read-only replay of the exposure study. Report strict feasibility and all losses separately."""
from pathlib import Path
import json, math, sys, statistics, itertools, hashlib, zipfile
import numpy as np
from scripts import agent_pipeline as ap, agent_results as ar, exposure_search as es, exposure_stats as st
from tdmodel.horizon_metrics import read
from tdmodel.trajectory_collect import file_sha
root=Path('runs/exposure-2026-12-28')

def require(ok,why):
    if not ok: raise ValueError(why)

def check_row(x):
    require(all(math.isfinite(x[k]) and x[k]>=0 for k in st.FIELDS),'bad number')
    require(all(isinstance(x[k],int) and not isinstance(x[k],bool) for k in st.COUNTS),'bad counts')
    require(x['cap']==600 and 0<x['search_s']<=600 and 0<x['targets']<=12*st.FULL,'search cap')
    require(x['all_train_targets']==x['targets']+st.FULL and 0<x['deploy_s'] and x['test_targets']>0,'deployment')
    require(x['search_seed']!=x['deploy_seed'] and x['lr']>0 and x['completed']<=x['started']<=x['proposed'],'selection')
    require(0<x['completed']*st.FULL<=x['targets']<=x['started']*st.FULL,'target count')
    require((x['policy']=='grid')==(x['calls']==0) and all((x[k]>0)==(x['calls']>0) for k in ('input_tokens','output_tokens','lm_s')),'model charges')
    require(math.isclose(x['search_s'],sum(x[k] for k in st.SECONDS)) and math.isclose(x['total_s'],x['search_s']+x['deploy_s']),'seconds')
    require(all(math.isclose(x[k],st.PRICE*x[t]) for k,t in [('usd','total_s'),('search_usd','search_s')]),'costs')
    x['deploy_over_s']=max(x['deploy_s']-st.RESERVE,0.)
    x['unused_search_s']=st.CAP-x['search_s']
    x['strict_pass']=int(x['deploy_over_s']==0)
    if x['strict_pass']: st._parse(x)

def collect():
    with es.binding() as search:
        plan=es.seal(root,audit=True)
        budget=ap.audit_deploy(root)
        require(budget==read(root/'deployment-budget.json'),'budget receipt')
        require(not list(root.rglob('*.failed.json')),'failed attempts need review')
        rows=[]
        for gpu in (0,1):
            receipt=search.validate(root,gpu)
            for d in es.datasets(gpu):
                runs=search.load_bank(root,receipt,d)
                picked=plan['selected'][d]
                deployed={j:ar.deployment(root,d,j,budget['choices']) for j in set(picked.values())}
                for policy in es.POLICIES:
                    j=picked[policy]
                    tr=read(root/'agent'/str(gpu)/f'{d}-{policy}.json')
                    x=ar.measure(policy,tr,st.CAP,runs,deployed[j])
                    require(x['index']==j and x['dataset']==d,'sealed choice')
                    x.update(es.bank.metadata(d))
                    check_row(x)
                    rows.append(x)
        physical=ar.physical(root,set(plan['queries']))
        require(len(rows)==1152 and physical['search_count']==864 and physical['deployment_count']==budget['deployments'],'coverage')
    return rows,budget,physical

def panels(rows):
    books=sorted(set(x['book'] for x in rows)); policies=sorted(es.POLICIES)
    cells={}; seeds={}; tests={}; identifiers={}
    for x in rows:
        k=x['book'],x['train_bytes'],x['seed_index']
        group=cells.setdefault(k,{})
        require(x['policy'] not in group,'duplicate')
        group[x['policy']]=x
        pair=(x['search_seed'],x['deploy_seed'])
        require(seeds.setdefault(k,pair)==pair and identifiers.setdefault(k,x['dataset'])==x['dataset'],'pair drift')
        require(tests.setdefault(x['book'],x['test_targets'])==x['test_targets'],'test size')
    require(len(books)==6 and set(cells)==set(itertools.product(books,st.LEVELS,st.SEEDS)),'contexts')
    require(len(set(identifiers.values()))==36 and all(set(g)==set(policies) for g in cells.values()),'policies')
    for b,l in itertools.product(books,st.LEVELS):
        require(len(set(seeds[b,l,0]+seeds[b,l,1]))==4,'pair reuse')
    draws=np.random.default_rng(st.DRAW_SEED).integers(6,size=(20000,6))
    groups={str(l):[l] for l in st.LEVELS}; groups['pooled']=st.LEVELS
    out={}; compliance={}
    for name,levels in groups.items():
        out[name]=st._panel(cells,books,levels,policies,draws)
        compliance[name]={}
        selected=[g for k,g in cells.items() if k[1] in levels]
        for policy in policies:
            sub=[g[policy] for g in selected]
            c=dict(n=len(sub),pass_both=sum(x['strict_pass'] for x in sub),above_675=sum(x['total_s']>675 for x in sub),
                   mean_unused_s=statistics.mean(x['unused_search_s'] for x in sub),max_deploy_s=max(x['deploy_s'] for x in sub),paired={})
            for other in ('qwen','grid','all','reversal_split'):
                pairs=[(g[policy],g[other]) for g in selected]
                mutual=[a['test']-b['test'] for a,b in pairs if a['strict_pass'] and b['strict_pass']]
                c['paired'][other]=dict(both=len(mutual),only_first=sum(a['strict_pass']>b['strict_pass'] for a,b in pairs),
                    only_other=sum(b['strict_pass']>a['strict_pass'] for a,b in pairs),neither=sum(not(a['strict_pass'] or b['strict_pass']) for a,b in pairs),
                    conditional_cell_delta=statistics.mean(mutual) if mutual else None)
            compliance[name][policy]=c
    def delta(name,control,b):return out[name][st.PRIMARY]['paired'][control]['by_book'][b]
    inter={control:st._paired({b:delta('60000',control,b)-delta('540000',control,b) for b in books},draws) for control in st.CONTROLS}
    return out,compliance,inter

def main(dest):
    rows,budget,physical=collect()
    out,compliance,inter=panels(rows)
    if not budget['over_reserve']:
        require(st.summarize(rows,expected_policies=es.POLICIES)['panels']==out,'strict cross-check')
    report={'scope':'Descriptive only. Deployment reserve violated.' if budget['over_reserve'] else 'Within frozen caps.',
      'search_seconds_cap':600,'reserve':75,'policies':list(es.POLICIES),'primary':st.PRIMARY,'challenger_60k':'split_low_reuse',
      'panels':out,'compliance':compliance,'interaction':inter,'budget':budget,'physical':physical,
      'bootstrap':{'unit':'book','draws':20000,'seed':st.DRAW_SEED},'freeze':file_sha(root/'freeze.json'),
      'notes':'Paired nats/byte, first minus control, averaged within six books. Intervals descriptive. Conditional cell deltas use both-compliant pairs only and can be biased. Cost = measured policy seconds times 4.39/7200. GPU sharing and one-off costs affect physical spend.'}
    encoded=json.dumps(report,indent=2,allow_nan=False)
    dest.mkdir(exist_ok=False)
    ar.save_csv(dest/'decisions.csv',rows)
    (dest/'summary.json').write_text(encoded+'\n')
    print('Analyzed',len(rows),budget['deployments'],len(budget['over_reserve']),report['scope'])
if __name__=='__main__': main(Path(sys.argv[1]))
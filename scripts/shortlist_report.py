"""Create summaries from the entire verified live and replayed trial."""
from collections import defaultdict
import csv
from datetime import datetime
import json
from statistics import mean, median

from scripts import shortlist_analysis as stats, shortlist_queue as q
from scripts.scale_plan import read, check, file_sha


def usage():
    history = defaultdict(list)
    for path in sorted((q.ROOT/'logs').glob('gpu-*.csv')):
        with path.open(newline='') as f:
            for fields in csv.reader(f,skipinitialspace=True):
                if len(fields) != 5:
                    raise ValueError('Incomplete GPU observation')
                ts,gpu,util,mem,watts = fields
                history[gpu].append((datetime.strptime(ts,'%Y/%m/%d %H:%M:%S.%f'),int(util),int(mem),float(watts)))
    data = {}
    for g in ('0','1'):
        series = sorted(history[g])
        duration = (series[-1][0]-series[0][0]).total_seconds()
        data[g] = dict(samples=len(series), elapsed_s=duration,
                       util_mean=mean(r[1] for r in series),util_median=median(r[1] for r in series),
                       peak_mib=max(r[2] for r in series), mean_watts=mean(r[3] for r in series))
    return data


def summarize(rows):
    """Descriptive sensitivity and failures. Never choose an arm by these slices."""
    s = defaultdict(list)
    for r in rows:
        for t in ([r['tier'],'main'] if r['tier']!='agent' else ['agent']):
            s[t,r['policy'],r['train_bytes']].append(r)
    slices = []
    for (t,name,n),v in sorted(s.items()):
        slices.append(dict(tier=t,policy=name,train_bytes=n,works=len({r['dataset'] for r in v}),
                           searches=len({r['key'] for r in v}),mean_test=mean(r['test'] for r in v),
                           mean_total_s=mean(r['total_s'] for r in v)))
    return slices


def build():
    q.audit()
    root = q.ROOT
    check(all(read(root/f'{p}.done.json')['codes']==[0,0] for p in q.PHASES),'Incomplete queue')
    sealed = file_sha(root/'sealed.json')
    plan = read(root/'sealed.json')
    rows,events = [],[]
    physical = defaultdict(int)
    for key,row in q.ITEMS.items():
        c,prop = q.menu(row)
        acts = read(root/'actions'/f'{key}.json')
        choices = plan['choices'][key]
        deployments = q.deploy(c,choices,sealed)
        _,bank,_ = q.contest(c,prop,plan['binding'])
        best = min(range(12),key=lambda i:bank[i]['validation'][-1])
        for f in (root/'search'/key).glob('*.json'):
            if f.name.endswith('.start.json'):
                continue
            entry = read(f)
            group = list(entry['records'].values()) if 'records' in entry else [entry]
            for rec in group:
                physical['search_targets'] += rec['targets']
                physical['full_search_runs' if rec['status']=='completed' else 'pruned_search_runs'] += 1
        physical['deployments'] += len(deployments)
        physical['deploy_targets'] += sum(r['targets'] for r in deployments.values())
        for name,v in acts.items():
            pick = v['choice']
            live = name in q.live_names(c)
            check(v['targets']==round(q.FULL*stats.FITS[name]) and v['output_tokens']==len(v['calls'])
                  and sum(v['seen'])*q.FULL//100==v['targets'],'Invalid policy budget')
            init = dict(key=key, tier=c['tier'], dataset=c['dataset'], seed=c['seed'],
                        train_bytes=c['train_bytes'],parameters=c['parameters'],policy=name,choice=pick,
                        fits=stats.FITS[name],search_s=v['seconds'],validation=v['validation'],live=live,
                        input_tokens=v['input_tokens'],output_tokens=v['output_tokens'],
                        over_search=v['seconds']>c['cap'])
            events.append(dict(**init,**c['configs'][pick],targets=v['targets'],updates=v['updates'],
                               model_s=v['model_s'],numeric_s=v['numeric_s'],training_s=v['training_s'],
                               starts=sum(t>0 for t in v['seen']),completions=v['seen'].count(100),
                               best_validation=bank[best]['validation'][-1],best_choice=best,
                               regret=v['validation']-bank[best]['validation'][-1]))
            for seed in c['deploy_seeds']:
                r = deployments[pick,seed]
                # Exclude one-off archive serialization from the final retraining cost.
                d = r['seconds'][-1]+r['test_s']
                total = d+v['seconds']
                rows.append(dict(**init,deploy_seed=seed,test=r['test'],deploy_s=d,total_s=total,
                                 usd=total*q.PRICE,over_deploy=d>c['cap']/4))
    check(len(events)==1608 and len(rows)==4824,'Missing comparisons')
    methods,info = stats.export(rows)
    startups = []
    for p in (root/'agent').glob('*/*.json'):
        r = read(p)
        if p.name.startswith('startup-'):
            startups.append({k:r[k] for k in ('gpu','transformers','torch','parameters','verify_s','elapsed_s')})
        else:
            physical['calls'] += 1
            physical['input_tokens'] += r['input_tokens']
            physical['output_tokens'] += r['output_tokens']
    gpu = usage()
    physical.update(gpu=gpu, starts=sorted(startups,key=lambda r:(r['gpu'],r['elapsed_s'])),
                    seconds_sampled=max(r['elapsed_s'] for r in gpu.values()),
                    sampled_usd=max(r['elapsed_s'] for r in gpu.values())*2*q.PRICE,
                    menu_count=len(list((root/'proposals').glob('*.json'))),
                    contests=len(q.ITEMS),policies=len({r['policy'] for r in events}),
                    live=sum(r['live'] for r in events), decisions=len(events), observations=len(rows),
                    freeze=file_sha(root/'freeze.json'),sealed=sealed,verified=file_sha(root/'verified.json'),
                    source=read(root/'freeze.json')['source'])
    for filename,content in [('searches.csv',stats._csv(events,raw=True)),
                             ('sizes.csv',stats._csv(summarize(rows),raw=True)),
                             ('timing.json',json.dumps(physical,sort_keys=True,indent=2,allow_nan=False)+'\n'),
                             ('freeze.json',(root/'freeze.json').read_text())]:
        p = stats.OUT/filename
        if not p.exists():
            p.write_text(content)
        check(p.read_text()==content, 'Report drift '+filename)
    print(info['decisions'],dict(physical))


if __name__ == '__main__':
    build()

"""Render the first-job CSV and optional summary as one offline brief.

    python -B -m scripts.firstjob_explorer [report-directory]
"""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from statistics import fmean

from scripts import firstjob_report as report
from scripts.check_direct_costs import require


def _rows(raw):
    reader = csv.DictReader(StringIO(raw.decode("utf-8")))
    require(tuple(reader.fieldnames or ()) == report.FIELDS, "Unexpected ledger header")
    for r in reader:
        for k in ("ordinal", "seed", "gpu", "targets", "eval_targets", "choice", "pct", "window", "fits"):
            r[k] = int(r[k])
        for k in ("seconds", "routing_s", "test_loss", "validation", "lr"):
            r[k] = float(r[k])
        yield r


def _prefixes(panel, price):
    """Reuse the report's full-precision resource and loss checks at every tick."""
    groups = {name: [] for name in report.NAMES}
    series = []
    for i in range(len(panel)):
        job = panel[i]
        totals, comparisons = {}, {}
        for name, rows in groups.items():
            rows.append(job[name])
            totals[name] = dict(report._totals(rows, price), loss=fmean(r["test_loss"] for r in rows))
        for ref in (*report.REFERENCES, "default"):
            comparisons[ref] = report._contrast(groups["pilot"], groups[ref], price)
        series.append(dict(work=job["pilot"]["dataset"], totals=totals, vs=comparisons))
    return series


def build(folder: Path) -> str:
    raw = (folder/"firstjob-searches.csv").read_bytes()
    rows = list(_rows(raw))
    src = folder/"firstjob.json"
    summary = json.loads(src.read_bytes()) if src.exists() else {}
    price = summary.get("pod_usd_per_hour", report.POD_USD_PER_HOUR)
    checked = report.summarize(rows, pod_usd_per_hour=price)
    if src.exists():
        require(all(summary[k] == checked[k] for k in ("primary", "references", "primary_pass_zero",
                                                        "campaigns", "total", "pod_usd_per_hour")),
                "Ledger differs from the first-job report")
    campaigns = {}
    for label, panel in report._panel(rows).items():
        result = checked["campaigns"][label]
        campaigns[label] = dict(planned=result["planned"], recipe=result.get("pilot"),
                                series=_prefixes(panel, price))
    data = dict(campaigns=campaigns, strict=checked["primary_pass_zero"],
                hold=bool(summary.get("requires_cost_reconciliation") or summary.get("failed_attempts")),
                price=summary.get("pod_usd_per_hour"), sha=sha256(raw).hexdigest())
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return PAGE.replace("{{data}}", payload)


PAGE = """<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>One search, many jobs · TD Model</title>
<style>
:root{--ink:#172d33;--muted:#52636a;--line:#d7dedb;--good:#006d5b;--bad:#9b411b;--paper:#f6f6f1}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);
font:15px/1.48 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1120px;margin:auto;padding:26px clamp(14px,3.5vw,45px)}
header,.row{display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap}
header{border-top:3px solid;padding-top:13px;color:var(--muted);font-size:13px}
header b,label,.tag{font-size:12px;font-weight:690;text-transform:uppercase;letter-spacing:.07em}
header b{color:var(--ink)}h1{font:normal clamp(32px,4.8vw,52px)/1.08 Georgia,serif;letter-spacing:-.035em;margin:24px 0 10px}
h2{font-size:18px;margin:0}p{margin:6px 0;color:var(--muted)}.intro{max-width:84ch}
#verdict{border-left:3px solid;padding:4px 0 4px 12px;margin:16px 0 22px;font-weight:650}
.good{color:var(--good)}.bad{color:var(--bad)}
section{border:1px solid var(--line);background:#fff;border-radius:14px;padding:clamp(12px,2vw,21px)}
.choices{display:grid;grid-template-columns:1fr 1fr;gap:16px}.choices>div{min-width:0}
select,button,input{cursor:pointer;accent-color:var(--good);font:inherit;color:inherit}
select,button{background:#fff;border:1px solid #b5c2c2;border-radius:7px;padding:8px 10px}
select{margin-top:5px;width:100%;font-size:16px}button{min-width:40px;font-weight:650}
button:disabled{opacity:.45;cursor:default}:focus-visible{outline:3px solid #2867a2;outline-offset:2px}
#route,#context,#note,footer{font-size:13px}#route{margin:12px 0 3px}
.selectjob{border-top:1px solid var(--line);margin-top:16px;padding-top:15px}
.selectjob strong{font-size:20px}#work{overflow-wrap:anywhere}
.seek{display:flex;gap:10px;margin:8px 0 14px;align-items:center}
input[type=range]{width:100%;min-width:0;height:38px;margin:0}
.plots{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}
article{border:1px solid var(--line);border-radius:10px;padding:14px 12px 8px}
article h3{font-size:14px;font-weight:590;margin:0}article b{display:block;font-size:clamp(22px,2.6vw,30px);letter-spacing:-.03em}
article p{font-size:12px;margin:0}svg{display:block;width:100%;font-size:11px;overflow:visible}
.summary{margin:18px 0 8px}.summary p{font-size:14px}#detail{font-size:14px;margin-top:14px}
table{width:100%;border-collapse:collapse;text-align:right;font-size:14px;margin-top:10px}
th,td{border-bottom:1px solid var(--line);padding:8px 4px}th:first-child{text-align:left}
tbody th{font-weight:490}th:nth-child(2),td:nth-child(2){background:#edf6f1;padding-right:10px}
footer{margin:18px 0 6px;overflow-wrap:anywhere}#source{font-size:12px}
@media(max-width:740px){.plots,.choices{grid-template-columns:1fr;gap:9px}main{padding-top:15px}
article{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.25fr);align-items:center;gap:4px;padding:10px}
article b{font-size:21px}article h3{font-size:13px}svg{font-size:15px}table{font-size:13px}
th,td{padding:7px 3px}th:nth-child(2),td:nth-child(2){padding-right:4px}
header{gap:3px}.selectjob strong{font-size:18px}}
@media(max-width:420px){article{display:block}article b{font-size:24px}svg{font-size:12px}
table{font-size:12px}tbody th{max-width:100px}}
</style></head>
<body><main>
<header><b>TD Model &nbsp; / &nbsp; Optimizer search</b><span>71.3M parameters · GELU byte Transformer</span></header>
<h1>When does one search pay off?</h1>
<p class="intro">Train six recipes on the first requested book. Deliver the model with the lowest validation loss
and reuse its recipe on each later book. Each job still selects its own checkpoint.
Can this halve active time and training targets without raising mean test loss?</p>
<div id="verdict"></div>
<section aria-label="Explore cumulative results">
<div class="choices">
<div><label for="campaign">Campaign</label>
<select id="campaign"><option value="main" id="mainChoice"></option><option value="stress" id="stressChoice"></option></select></div>
<div><label for="ref">Compare the pilot with</label>
<select id="ref"><option value="fixed2">Fixed pair</option><option value="wide6">All six recipes</option>
<option value="default">Known default · diagnostic</option></select></div>
</div>
<p id="route"></p><p id="context"></p>
<div class="selectjob"><div class="row"><strong id="count"></strong><span id="work"></span></div>
<div class="seek"><button id="back" aria-label="One fewer job">−</button>
<input type="range" id="jobs" min="1" step="1" aria-label="Include the first N jobs">
<button id="next" aria-label="One more job">+</button><button id="end">Last</button></div></div>
<div class="plots">
<article><div><h3>Active time saved</h3><b id="time"></b><p>Goal ≥ 50%</p></div><div id="timeChart"></div></article>
<article><div><h3>Training targets saved</h3><b id="targets"></b><p>Goal ≥ 50%</p></div><div id="targetChart"></div></article>
<article><div><h3>Mean test loss change</h3><b id="loss"></b><p>Goal ≤ 0 nats per byte</p></div><div id="lossChart"></div></article>
</div>
<p id="note">Each dot marks the cumulative result through the selected job. Dashed lines mark the goals.
Gray lines show later results. Negative savings mean extra cost. A negative loss change favors the pilot.</p>
<div class="summary" aria-live="polite"><h2 id="decision"></h2><p id="crossing"></p></div>
<table aria-label="Totals through the selected job"><thead><tr>
<th scope="col">Through job <span id="n"></span></th><th scope="col">Pilot</th><th scope="col" id="baseline"></th></tr>
</thead><tbody id="totals"></tbody></table>
<p id="detail"></p>
</section>
<footer><p id="price"></p>
<p>Active time includes routing, fitting, averaging, selection and test evaluation on ready workers.
It excludes idle time, setup of the shared environment and archiving. Each job contributes equally to mean loss.
The full main campaign must meet all three goals against both the fixed pair and all six.
The known default is a separate diagnostic.</p>
<p id="scope"></p>
<p id="source"></p></footer>
<noscript>Enable JavaScript to explore the local results.</noscript>
</main>
<script type="application/json" id="data">{{data}}</script>
<script>
const el = id => document.getElementById(id);
const data = JSON.parse(el('data').textContent);
const title = {fixed2:'Fixed pair',wide6:'All six',default:'Default'};
const info = {fixed2:'The fixed pair uses rates 0.0002 and 0.0031 on each book.',
              wide6:'The six-recipe search starts over on each book.',
              default:'The known default uses AdamW at 0.00075 on every book with no search.'};
const put = (id,value) => {el(id).textContent = value};
const count = x => x.toLocaleString('en-US');
const fmt = (x,n) => x && Math.abs(x)<0.5*10**(-n) ? x.toExponential(2) : x.toFixed(n);
const change = x => (x>0?'+':'') + fmt(x,5);
const pct = x => (x<.5 && 100*x>=49.95 ? '<50' : fmt(x*100,1))+'%';
const color = (id,ok) => {el(id).className=data.hold?'':ok?'good':'bad'};
const stress = data.campaigns.stress, main = data.campaigns.main;
put('mainChoice','Main · '+main.series.length+' jobs · 180,000 bytes per book');
put('stressChoice',stress.series.length ? 'Stress · '+stress.series.length+' of '+stress.planned+
    ' jobs · 60,000 bytes per book' : 'Stress · no jobs observed');
el('stressChoice').disabled=!stress.series.length;
put('verdict',data.hold?'Cost review pending. Savings are provisional.':
    'Full main campaign · '+(data.strict?'Met all three goals against both references.':
    'Fell short of at least one goal against the two references.'));
color('verdict',data.strict);
put('source','firstjob-searches.csv · SHA-256 '+data.sha);
put('scope',(stress.series.length?'Stress reuses main books with different seeds, less training data and a new pilot. ':
    'No stress jobs were observed. ')+
    'Each campaign has one pilot. The cumulative results overlap and do not provide independent replications.');
put('price',data.price?'Estimated active costs allocate half the $'+fmt(data.price,2)+
    ' hourly two-GPU rate per worker. The rental bill also includes idle time.':
    'Only measured worker time is available. Rental costs are omitted.');
function chart(id,values,n,goal,domain,ink){
    const lo=Math.min(0,goal,...domain), hi=Math.max(0,goal,...domain);
    const padding=(hi-lo || .001)*.13;
    const x=i=>values.length===1?161:54+215*i/(values.length-1);
    const y=v=>99-90*(v-lo+padding)/(hi-lo+2*padding);
    const path=k=>values.slice(0,k).map((v,i)=>(i?'L':'M')+x(i)+' '+y(v)).join(' ');
    const last=values.length===1?'':`<text x="269" y="119" text-anchor="end">${values.length}</text>`;
    const ticks=[goal];
    for(const v of [lo,hi,0]){
        if(ticks.every(t=>Math.abs(y(t)-y(v))>=18))ticks.push(v);
    }
    const label=v=>goal===0?(v===0?'0':v.toPrecision(2)):Math.round(100*v)+'%';
    el(id).innerHTML=`<svg viewBox="0 0 284 124" aria-hidden="true" fill="#52636a">
      ${ticks.map(v=>`<text x="47" y="${y(v)+4}" text-anchor="end">${label(v)}</text>`).join('')}
      <path d="M54 ${y(goal)}H269" stroke="#697679" stroke-dasharray="4 4"/>
      <path d="${path(values.length)}" fill="none" stroke="#c9d2d2" stroke-width="2.5"/>
      <path d="${path(n)}" fill="none" stroke="${ink}" stroke-width="2.5" stroke-linejoin="round"/>
      <path d="M${x(n-1)} ${y(values[n-1])}V102" stroke="${ink}" stroke-dasharray="2 2"/>
      <circle cx="${x(n-1)}" cy="${y(values[n-1])}" r="4.6" fill="${ink}" stroke="white" stroke-width="1.5"/>
      <text x="47" y="119" text-anchor="end">Job</text>
      <text x="${x(0)}" y="119">1</text>${last}</svg>`;
}
function draw(){
    const campaign=data.campaigns[el('campaign').value], rows=campaign.series, ref=el('ref').value;
    const n=+el('jobs').value, job=rows[n-1], a=job.totals.pilot, b=job.totals[ref];
    const v=job.vs[ref], pilot=campaign.recipe;
    const optimizer=pilot.choice<2?'Adam':'AdamW';
    put('route','Job 1 · '+pilot.dataset+' selected '+optimizer+' at learning rate '+pilot.lr+'. '+info[ref]);
    put('context',campaign===main?'Main results use the preselected book order.':
        'Separate stress results cover '+rows.length+' of '+campaign.planned+' planned jobs. Admission depended on time.');
    put('count',n+' of '+rows.length+' jobs included');
    put('work','Latest book · '+job.work);
    el('back').disabled=n<=1;
    el('end').disabled=el('next').disabled=n>=rows.length;
    put('time',pct(v.seconds_saving));color('time',v.pass_seconds);
    put('targets',pct(v.targets_saving));color('targets',v.pass_targets);
    put('loss',change(v.test_delta));color('loss',v.pass_loss);
    const line=k=>rows.map(r=>r.vs[ref][k]);
    const t=line('seconds_saving'), u=line('targets_saving'), d=line('test_delta');
    chart('timeChart',t,n,.5,t.concat(u),'#006d5b');
    chart('targetChart',u,n,.5,t.concat(u),'#2b549a');
    chart('lossChart',d,n,0,d,'#87468d');
    const status=v.pass_zero?'All three goals met':'One or more goals missed';
    put('decision',data.hold?'Pending cost review':status+' through job '+n+' vs '+title[ref].toLowerCase());
    color('decision',v.pass_zero);
    const first=v.first_cumulative_job.half_cost_no_loss;
    put('crossing',data.hold?'Review failed attempts before interpreting costs.':
        first?'First met all three at job '+first+'. A later job can reverse that result.':
        'No prefix through this job met all three goals against this control.');
    put('baseline',title[ref]);put('n',n);
    const row=(label,key,format)=>`<tr><th scope="row">${label}</th><td>${format(a[key])}</td><td>${format(b[key])}</td></tr>`;
    el('totals').innerHTML=row('Fits','fits',count)+row('Active seconds','seconds',x=>fmt(x,2))+
        (data.price?row('Active cost, USD','usd',x=>'$'+fmt(x,4)):'')+
        row('Training targets','targets',count)+row('Evaluation targets','eval_targets',count)+
        row('Mean test loss','loss',x=>fmt(x,5));
    put('detail','Pilot test loss was lower on '+v.better+', equal on '+v.ties+' and higher on '+v.worse+
        ' of '+n+'. Identical weights on '+v.same_weights+' of '+n+'. Including evaluation, target savings were '+
        pct(v.all_targets_saving)+'.');
}
function seek(n){el('jobs').value=n;draw()}
function reset(){
    const n=data.campaigns[el('campaign').value].series.length;
    el('jobs').max=n;el('jobs').disabled=n===1;seek(n);
}
el('back').onclick=()=>seek(+el('jobs').value-1);
el('next').onclick=()=>seek(+el('jobs').value+1);
el('end').onclick=()=>seek(el('jobs').max);
el('campaign').onchange=reset;
el('ref').onchange=el('jobs').oninput=draw;
reset();
</script></body></html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=report.OUT)
    folder = parser.parse_args().folder
    dest = folder/"explorer.html"
    dest.write_text(build(folder), encoding="utf-8")
    print(dest)

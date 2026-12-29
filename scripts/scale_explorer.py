"""Render the checked six-fit ledgers as one offline, read-only HTML page."""
from __future__ import annotations

import json

from scripts import scale_report as report


LABELS = {
    "reuse_32": "Six-fit reuse rule", "blend50": "50/50 hybrid", "qwen": "Qwen ranking",
    "qwen_direct": "Qwen direct", "balanced_grid": "Balanced grid", "grid": "Fixed grid",
    "successive_halving": "Successive halving", "hyperband": "Finite Hyperband",
    "gp_ei": "GP expected improvement", "random": "Random search",
    "two_low": "Two lowest rates", "early": "Early validation", "rp_local": "Local retrieval",
    "reversal_split": "Split forecast", "blend25": "25% retrieval + 75% split",
    "blend75": "75% retrieval + 25% split", "reuse_low": "Hybrid protecting low rate",
    "blend_qwen": "Hybrid + Qwen vote", "qwen_both": "Qwen at both gates",
    "blend_both": "Hybrid then Qwen", "fixed_qwen": "Fixed bundles · Qwen ranking",
    "fixed_blend50": "Fixed bundles · hybrid", "fixed_reuse_32": "Fixed bundles · reuse rule",
}
TITLES = {**report.scale.books.TITLES, **report.factor.books.TITLES, "south": "South"}
MENU = {"rates": "Rates", "bridge": "Joint", "large": "Joint", "stress": "Joint",
        "factor": "Factorial"}


def build(folder):
    """Require the full ledger to agree with the archived summary before rendering."""
    ledger = folder / "decisions.csv"
    summary = report.analyze(report.parse(ledger))
    summary["ledger_sha256"] = report.file_sha(ledger)
    report.check(summary == report.read(folder / "summary.json"), "Summary and ledger differ")
    result = {}
    for tier in report.TIERS:
        module = report.factor if tier == "factor" else report.scale
        config = next(c for c in module.ITEMS.values() if c["tier"] == tier)
        panels = dict(summary["tiers"][tier])
        if tier in ("bridge", "large", "stress"):
            panels["matched"] = summary["matched"][tier]
        views = {}
        for size, panel in panels.items():
            views[size] = {
                name: dict(**{k: item["mean"][k] for k in ("test", "tokens", "usd", "total_s", "updates")},
                           books={TITLES[k]: v for k, v in item["test_by_book"].items()},
                           n=item["count"], over=item["overruns"])
                for name, item in panel.items()
            }
        result[tier] = dict(title=f"{MENU[tier]} · {config['parameters']/1e6:.2f}M",
                            search=config["cap"], deploy=config["reserve"], views=views)
    report.check(set(LABELS) == set(report.scale.policy.METHODS) | set(report.factor.policy.METHODS),
                 "Missing strategy labels")
    data = dict(tiers=result, labels=LABELS, targets=6*report.policy.FULL, sha=summary["ledger_sha256"])
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return PAGE.replace("{{data}}", payload)


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>Six fits per search · TD Model</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f9f8f4;color:#183337;font:15px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1100px;padding:32px 4vw 50px;margin:auto}
header{border-top:4px solid #08695e;padding-top:16px}
small{color:#08695e;font-weight:700;letter-spacing:.14em}
h1{font:normal clamp(32px,5vw,48px)/1.06 Georgia,serif;letter-spacing:-.035em;margin:12px 0}
h2{font-size:17px;margin:0}p{margin:5px 0;color:#506467}
nav,.line{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
nav{margin:22px 0 10px}label{font-size:12px;font-weight:620;flex:auto}
select{display:block;width:100%;border:1px solid #b2c4c0;border-radius:5px;background:white;
  font:500 14px system-ui;color:inherit;margin-top:4px;padding:9px 6px}
section{display:flex;flex-wrap:wrap;gap:16px;align-items:stretch;margin:20px 0 25px;
  border-radius:10px;border:1px solid #d3ded9;background:white;overflow:hidden}
aside{flex:1 1 265px;padding:21px;background:#e9f2ee}figure{flex:3 1 460px;margin:0;padding:20px}
aside b{font-size:22px;letter-spacing:-.03em}aside div div{display:flex;align-items:center;
  justify-content:space-between;border-top:1px solid #c5d6d2;padding-top:7px;margin-top:9px}
aside span,figcaption,p,footer{font-size:13px}
#books{margin:12px 0}.book{display:grid;grid-template-columns:34% auto 85px;align-items:center;
  gap:6px;padding:6px 0;font-size:14px}.book b{text-align:right;font-weight:600}
.bar{background:linear-gradient(to right,transparent calc(50% - .5px),#71817f calc(50% - .5px),
  #71817f calc(50% + .5px),transparent calc(50% + .5px));padding:5px 0}
.bar i{display:block;height:11px}.lower{color:#006a60}.higher{color:#974020}
.line select{width:auto}.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px}
th,td{text-align:right;border-bottom:1px solid #d7dedb;padding:8px}
th{font-size:12px;color:#455d5d}th:first-child,td:first-child{text-align:left}
tr.focus{background:#dbefea}tr.reference{background:#fae9dd}
tbody tr:hover{background:#e7eaeb}footer{margin-top:20px;overflow-wrap:anywhere}
button{background:none;border:0;color:inherit;font:inherit;cursor:pointer;text-decoration:underline;
  text-decoration-color:#b5c8c3;text-underline-offset:3px;padding:0}
@media(max-width:640px){main{padding:16px 12px}label{flex-basis:45%;min-width:0}
  aside,figure{padding:14px}section{gap:0}.book{font-size:12px;grid-template-columns:33% auto 66px}}
</style></head><body><main>
<header><small>TD MODEL &nbsp; / &nbsp; EXPERIMENTAL SEARCH</small>
<h1>How far can six fits go?</h1>
<p>Compare fresh-seed test loss, estimated cost and Qwen3-32B tokens under the same training target budget.</p></header>
<nav aria-label="Comparison">
<label>Search menu and model<select id="tier"></select></label>
<label>Training bytes<select id="size"></select></label>
<label>Strategy<select id="a"></select></label>
<label>Compare against<select id="b"></select></label></nav>
<p id="scope"></p><p id="limits"></p><p id="context"></p>
<noscript>Enable JavaScript to explore the embedded measurements.</noscript>
<section aria-live="polite">
<aside><h2 id="pair"></h2><p>Strategy minus comparison, per search.</p><div id="metrics"></div></aside>
<figure><h2>Test loss difference by book</h2>
<p>Left of zero favors the strategy. Right favors the comparison.</p>
<div id="books"></div><figcaption id="score"></figcaption></figure>
</section>
<div id="widths"></div>
<div class="line"><h2>All strategies</h2>
<select aria-label="Sort strategies" id="order">
<option value="test">Lowest test loss</option><option value="usd">Lowest cost</option>
<option value="tokens">Fewest Qwen tokens</option></select></div>
<p>Choose a name to compare it above. Loss is in nats per byte. Each book has equal weight.</p>
<div class="scroll"><table><thead><tr><th>Strategy</th><th>Test loss</th><th>Est. USD</th>
<th>A100 seconds</th><th>Qwen tokens</th><th>Search updates</th><th>Overruns</th></tr></thead>
<tbody id="table"></tbody></table></div>
<footer><p>The reuse rule takes the two lowest rates per group at 60k bytes and the middle pair at 180k.
The hybrid averages the ranks from retrieval and split forecasts at 20% of training.
A validation check at 60% selects the finalist unless Qwen handles the second gate.</p>
<p>Search targets are matched. Time and update counts can vary. Warm replay charges include selection,
training, retraining and test at $4.39 per two A100s per hour. They exclude model loading, checkpoint
transfers and audit work. Qwen tokens include prompts and responses. Overruns count contexts exceeding
either time cap and remain in the means.</p>
<p>The joint menus bundle batch size, decay and optimizer. Use the matched two-book subset to compare
the three joint widths. The factorial menus cross all four settings on separate nonfiction works.
Repeated seeds and text sizes do not add independent books. The sorted methods are exploratory.</p>
<p id="source"></p></footer></main>
<script type="application/json" id="data">{{data}}</script>
<script>
'use strict';
const el=id=>document.getElementById(id);
const {tiers,labels,targets,sha}=JSON.parse(el('data').textContent);
const sizes={all:'Both sizes',60000:'60,000',180000:'180,000',matched:'Both · matched books'};
const fmt=(x,n=0)=>x.toLocaleString('en-US',{minimumFractionDigits:n,maximumFractionDigits:n});
const sign=(x,n)=>((x<0?'−':x>0?'+':'')+
  (x!==0 && Math.abs(x)<0.5*10**(-n)?Math.abs(x).toExponential(2):fmt(Math.abs(x),n)));
function options(id,keys,label,defaultKey){
  const node=el(id), previous=node.value;
  node.innerHTML=keys.map(k=>`<option value="${k}">${label(k)}</option>`).join('');
  node.value=keys.includes(previous)?previous:defaultKey;
}
function changeTier(){
  const t=tiers[el('tier').value], names=Object.keys(labels).filter(k=>k in t.views.all);
  options('size',Object.keys(sizes).filter(k=>k in t.views),k=>sizes[k],'all');
  options('a',names,k=>labels[k],'reuse_32');
  options('b',names,k=>labels[k],'qwen');
  draw();
}
function draw(){
  const key=el('tier').value,t=tiers[key],size=el('size').value,rows=t.views[size];
  const a=el('a').value,b=el('b').value,A=rows[a],B=rows[b];
  const diffs=Object.entries(A.books).map(([title,x])=>[title,x-B.books[title]]);
  const extent=Math.max(...diffs.map(d=>Math.abs(d[1])))||1;
  el('scope').textContent=`${diffs.length} books · ${A.n} contexts per strategy · ${fmt(targets)} byte targets per search + one fresh fit and test`;
  const over=Object.values(rows).reduce((n,r)=>n+r.over,0);
  el('limits').textContent=`Warm caps per context · ${fmt(t.search)} s search and ${fmt(t.deploy)} s deployment · ${over} of ${A.n*Object.keys(rows).length} decisions exceeded a cap.`;
  el('context').textContent=key==='factor'?
    'Qwen proposes three bundles from eight for the adaptive strategies, including the reuse rule and hybrid. Fixed bundles isolate ranking.':
    size==='matched'?'Same two books, both text sizes and first seed at every joint width.':
    'The reuse rule, hybrid and Qwen ranker each use the same three groups of four rates. Qwen direct chooses six full trials sequentially.';
  el('pair').textContent=labels[a]+' vs '+labels[b];
  el('metrics').innerHTML=[['test','Test loss',5],['usd','Estimated USD',5],['tokens','Qwen tokens',1]]
    .map(([k,name,n])=>`<div><span>${name}</span><b>${sign(A[k]-B[k],n)}</b></div>`).join('');
  el('books').innerHTML=diffs.map(([book,d])=>{
    const width=50*Math.abs(d)/extent;
    return `<div class="book"><span>${book}</span><div class="bar"><i style="background:${d<0?'#087267':'#b05836'};width:${width}%;margin-left:${d<0?50-width:50}%"></i></div><b class="${d<0?'lower':d>0?'higher':''}">${sign(d,5)}</b></div>`;
  }).join('');
  const wins=diffs.filter(d=>d[1]<0).length,ties=diffs.filter(d=>d[1]===0).length;
  el('score').textContent=`Strategy wins ${wins} · Ties ${ties} · Comparison wins ${diffs.length-wins-ties}. Bars rescale with the selection.`;
  el('widths').innerHTML=size==='matched'?
    `<h2>Same books and seeds across model sizes</h2>
    <div class="scroll"><table><thead><tr><th>Joint menu</th><th>Strategy loss</th><th>Comparison loss</th>
    <th>Loss difference</th><th>USD difference</th></tr></thead><tbody>`+
    ['bridge','large','stress'].map(k=>{
      const m=tiers[k].views.matched;
      return `<tr><td>${tiers[k].title}</td><td>${fmt(m[a].test,5)}</td><td>${fmt(m[b].test,5)}</td>
        <td>${sign(m[a].test-m[b].test,5)}</td><td>${sign(m[a].usd-m[b].usd,5)}</td></tr>`;
    }).join('')+'</tbody></table></div><br>':'';
  const order=el('order').value;
  el('table').innerHTML=Object.keys(rows).sort((x,y)=>rows[x][order]-rows[y][order]||rows[x].test-rows[y].test)
    .map(k=>{
      const r=rows[k];
      return `<tr class="${k===a?'focus':k===b?'reference':''}"><td><button data-id="${k}">${labels[k]}</button></td>
      <td>${fmt(r.test,5)}</td><td>${fmt(r.usd,5)}</td><td>${fmt(r.total_s,1)}</td>
      <td>${fmt(r.tokens,1)}</td><td>${fmt(r.updates,1)}</td><td>${r.over}/${r.n}</td></tr>`;
    }).join('');
}
options('tier',Object.keys(tiers),k=>tiers[k].title,'rates');
el('source').textContent='Decision ledger SHA-256 · '+sha;
el('tier').onchange=changeTier;
for(const id of ['size','a','b','order']) el(id).onchange=draw;
el('table').onclick=e=>{if(e.target.dataset.id){el('a').value=e.target.dataset.id;draw()}};
changeTier();
</script></body></html>
"""


if __name__ == "__main__":
    dest = report.OUT / "explorer.html"
    dest.write_text(build(report.OUT), encoding="utf-8")
    print(dest)

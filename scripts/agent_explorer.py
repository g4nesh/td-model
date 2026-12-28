"""Build an offline comparison from the audited agent decision ledger.

    python -m scripts.agent_explorer reports/agent-2026-12-28
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
from statistics import mean

CAPS = (600, 450, 300)
PRIMARY = "high_rp_local"
REFERENCE = "qwen"
FLOATS = ("test", "lr", "usd", "search_s", "deploy_s")
COUNTS = ("input_tokens", "output_tokens", "all_train_targets", "rounds")
KEYS = ("dataset", "policy", "cap", "search_seed", "deploy_seed")
BOOKS = dict(grant="Grant’s memoirs", ulysses="Ulysses", germinal="Germinal",
             honglou="Dream of the Red Chamber", sposi="I promessi sposi",
             kant="Critique of Pure Reason", federalist="The Federalist Papers", maias="Os Maias")


def bundle(source):
    """Match by work, never CSV order. A shared deployed rate must have a single test score."""
    raw = source.read_bytes()
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8")))
    header = reader.fieldnames or []
    if len(set(header)) != len(header) or not set(KEYS + FLOATS + COUNTS) <= set(header):
        raise ValueError("Missing or duplicate decision columns")
    panels = {cap: {} for cap in CAPS}
    seeds, tests, policies = {}, {}, []
    for row in reader:
        name, policy = row["dataset"], row["policy"]
        cap = int(row["cap"])
        if cap not in panels or not all(re.fullmatch("[a-z][a-z0-9_]*", s) for s in (name, policy)):
            raise ValueError("Unknown budget or invalid identifier")
        pair = int(row["search_seed"]), int(row["deploy_seed"])
        if pair[0] == pair[1] or seeds.setdefault(name, pair) != pair:
            raise ValueError("Unmatched seeds")
        rec = {k: float(row[k]) for k in FLOATS} | {k: int(row[k]) for k in COUNTS}
        if (not all(math.isfinite(x) and x >= 0 for x in rec.values()) or rec["lr"] == 0
                or rec["rounds"] < 1 or rec["search_s"] > cap
                or not math.isclose(rec["usd"], (rec["search_s"] + rec["deploy_s"]) * 4.39 / 7200)):
            raise ValueError("Invalid test, token or cost entry")
        result = rec["test"], rec["deploy_s"]
        if tests.setdefault((name, rec["lr"]), result) != result:
            raise ValueError("Inconsistent deployments")
        work = panels[cap].setdefault(policy, {})
        if name in work:
            raise ValueError("Duplicate book for policy and cap")
        work[name] = rec
        if policy not in policies:
            policies.append(policy)
    if not {PRIMARY, REFERENCE} <= set(policies):
        raise ValueError("Missing primary comparison")
    for panel in panels.values():
        if set(panel) != set(policies) or any(v.keys() != seeds.keys() for v in panel.values()):
            raise ValueError("Incomplete paired panel")
    for name in seeds:
        for policy in policies:
            sequence = [panels[cap][policy][name] for cap in CAPS]
            for a, b in zip(sequence, sequence[1:]):
                if (b["rounds"] > a["rounds"] or (b["rounds"] == a["rounds"] and a != b)
                        or any(b[k] > a[k] for k in ("search_s", *COUNTS))):
                    raise ValueError("Caps must truncate a common search")
    data = {}
    for cap, panel in panels.items():
        data[cap] = {}
        for policy, rows in panel.items():
            summary = {k: mean(r[k] for r in rows.values()) for k in ("test", "search_s")}
            summary.update({k: sum(r[k] for r in rows.values())
                            for k in ("usd", "input_tokens", "output_tokens", "all_train_targets")})
            data[cap][policy] = dict(summary=summary, books=[
                [r["test"], r["lr"], r["rounds"]] for r in (rows[n] for n in seeds)])
    return dict(panels=data, policies=policies, books=[BOOKS.get(n, n) for n in seeds],
                a=PRIMARY, b=REFERENCE, sha256=hashlib.sha256(raw).hexdigest())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args(argv)
    data = bundle(args.report / "decisions.csv")
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    out = args.report / "explorer.html"
    out.write_text(PAGE.replace("%%DATA%%", payload), encoding="utf-8")
    print(out)


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Training dynamics · Search comparison</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f5f6f2;color:#192827;font:15px/1.45 system-ui,sans-serif}
main{width:min(1100px,94%);margin:36px auto}h1,h2,p{margin:0}h1{font-size:clamp(27px,4vw,41px);letter-spacing:-.045em}
h2{font-size:19px;letter-spacing:-.02em}.muted,small,footer{color:#52645f}
.kicker,label,th,.label{font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.085em}
.kicker{color:#00695c}.controls,.line,.tabs{display:flex;align-items:center;gap:12px}
.controls{margin:24px 0 10px;align-items:flex-end;flex-wrap:wrap}label{flex:1;min-width:220px}
button,select{border:1px solid #bcc9c4;background:white;border-radius:7px;color:inherit;font:500 14px system-ui;cursor:pointer;height:40px;padding:0 13px}
select{display:block;width:100%;font-family:ui-monospace,monospace;margin-top:5px}
.tabs{gap:3px}.tabs button{padding:0 11px}.tabs [aria-pressed=true]{background:#193834;color:white;border-color:#193834}
button:hover,select:hover{border-color:#00695c}button:focus-visible,select:focus-visible{outline:3px solid #588edf}
section{margin-top:20px;border:1px solid #d7dfdb;border-radius:12px;background:white;overflow:hidden}
.line{justify-content:space-between;flex-wrap:wrap;padding:17px 20px;gap:5px}
.scroll{overflow:auto}table{font-variant-numeric:tabular-nums;border-collapse:collapse;text-align:right;width:100%;white-space:nowrap;font-size:14px}
th,td{padding:10px 14px;border-top:1px solid #e5ebe8}th{background:#f8faf9;color:#4e605b;letter-spacing:.04em}
td:first-child,th:first-child{text-align:left;padding-left:20px}td:last-child,th:last-child{padding-right:20px}
tfoot{font-weight:650;background:#f4f8f6}code{font:13px ui-monospace,monospace}
.good{color:#006c5e}.bad{color:#a5421c}.neutral{color:#60706c}
.bar{position:relative;background:linear-gradient(to right,transparent 49.8%,#acbdb6 49.8%,#acbdb6 50.2%,transparent 50.2%);height:19px;min-width:155px}
.bar i{height:11px;position:absolute;top:4px;background:currentColor;border-radius:2px}
.note{border-top:1px solid #e5ebe8;padding:12px 20px;font-size:13px;color:#52645f}
footer{font-size:13px;margin:20px 2px;overflow-wrap:anywhere}footer small{display:block;margin-top:6px}
@media(max-width:750px){main{margin:20px auto}.controls{display:grid;grid-template-columns:1fr auto}
.controls label{grid-column:1;min-width:0}.swap{grid-row:1/3;grid-column:2}.tabs{grid-column:1/3}
th,td{padding:9px 10px}.line{padding:14px}.note{padding:12px 14px}}
</style></head><body><main>
<header><div class="kicker">TD Model &nbsp; / &nbsp; Qwen3-32B</div>
<h1>Which runs should we finish?</h1>
<p class="muted">Compare learning-rate searches on the same books. Each selected rate is trained again with a fresh seed.</p></header>
<div class="controls">
<label>Policy A<select id="a"></select></label>
<button class="swap" id="swap" aria-label="Swap policies">⇄ Swap</button>
<label>Reference B<select id="b"></select></label>
<div class="tabs" role="group" aria-label="Search budget per book in seconds">
<button data-cap="600">600 s</button><button data-cap="450">450 s</button><button data-cap="300">300 s</button></div>
</div>
<p id="budget" class="muted"></p>
<small id="methods"></small>
<section><div class="line"><h2>Cost and quality</h2><span id="score" aria-live="polite"></span></div>
<div class="scroll"><table aria-label="Paired search metrics"><thead><tr><th>Policy</th><th>Mean test loss</th><th>Mean search</th>
<th>Total cost</th><th>Input tokens</th><th>Output tokens</th><th>Training targets</th></tr></thead>
<tbody id="metrics"></tbody><tfoot id="delta"></tfoot></table></div>
<p class="note">Mean loss in nats per byte gives each book equal weight. Dollar totals cover search, retraining and testing across all books at $2.195 per A100-hour.
Token counts cover Qwen calls. Training targets count model training bytes separately.</p></section>
<section><div class="line"><h2>Fresh test loss by book</h2>
<small><strong class="good">← Lower for A</strong> &nbsp; Nats per byte &nbsp; <strong class="bad">Lower for B →</strong></small></div>
<div class="scroll"><table aria-label="Book results"><thead><tr><th>Work</th><th>A loss</th><th>B loss</th><th>A − B</th>
<th style="text-align:center">Loss difference</th><th>Rates A / B</th><th>Rounds A / B</th></tr></thead>
<tbody id="books"></tbody></table></div>
<p class="note">Negative differences favor A. The zero line is centered and the scale adjusts to the largest absolute difference.
Ties use the full recorded precision.</p></section>
<footer>The search cap applies per book. Costs are reconstructed from recorded timings and exclude shared setup.
The study uses the same trained result whenever two policies choose the same rate on a book.
<small id="source"></small></footer></main>
<script type="application/json" id="data">%%DATA%%</script>
<script>
const el=id=>document.getElementById(id), data=JSON.parse(el('data').textContent);
const A=el('a'), B=el('b'), tabs=document.querySelectorAll('[data-cap]');
const methods={
 high_rp_local:'Keep the highest proposed rate and a second chosen from similar recipes and early curves.',
 qwen:'Qwen proposes rates and reranks them after 20% of training.',
 high_recipe:'Keep the highest rate and a second based on the recipe alone.',
 qwen_direct:'Train the first two Qwen proposals directly.',
 extremes:'Train the lowest and highest proposed rates.',
 all:'Finish all four Qwen proposals.', grid:'Use a fixed grid without Qwen calls.',
 halving:'Cut four runs to three at 10% and to two at 30%.',
 early:'Rank by validation loss at 20%.', gap_ratio:'Forecast loss from the generalization gap ratio.',
 reversal_split:'Predict training loss and gap separately.', traj_progress:'Forecast remaining progress.',
 traj_blend:'Blend forecasts of the remaining learning curve.',
 rp_local:'Rank by similar recipes and early curves.', rp_local_curves:'Match earlier curves alone.',
 rp_local_hedge:'Choose a pair jointly across nearby outcomes.', rp_vote:'Combine rankings from nine predictors.',
 rp_paired:'Use ridge regression on recipes, validation trends and loss gaps.',
 fusion75_gap_ratio:'Combine 75% gap ratio and 25% Qwen scores.',
 fusion75_traj_progress:'Combine 75% progress and 25% Qwen scores.',
 rank50_rp_local:'Give equal weight to Qwen and local predictor ranks.'
};
let cap=600;
const fmt=(x,n=0)=>Math.abs(x).toLocaleString('en-US',{minimumFractionDigits:n,maximumFractionDigits:n});
const sign=x=>x===0?'':x<0?'−':'+', tone=x=>x===0?'neutral':x<0?'good':'bad';
function values(title,r,diff=false){
 const cell=(x,n=0,unit='',prefix='')=>(diff?sign(x):'')+prefix+fmt(x,n)+unit;
 const fields=[cell(r.test,6),cell(r.search_s,1,' s'),cell(r.usd,4,'','$'),
               cell(r.input_tokens),cell(r.output_tokens),cell(r.all_train_targets)];
 return '<tr><td>'+title+'</td>'+fields.map(v=>'<td>'+v+'</td>').join('')+'</tr>';
}
function render(){
 const panel=data.panels[cap], a=panel[A.value], b=panel[B.value];
 tabs.forEach(t=>t.setAttribute('aria-pressed',String(+t.dataset.cap===cap)));
 el('budget').textContent=cap===600?'Primary budget of 600 seconds per book. Only completed search rounds count.':
   cap+' seconds per book. This truncates the 600-second search at the last complete round that fits.';
 el('methods').textContent='A · '+(methods[A.value]||A.value)+'   B · '+(methods[B.value]||B.value);
 el('metrics').innerHTML=values('A',a.summary)+values('B',b.summary);
 const delta={};
 for(const k in a.summary)delta[k]=a.summary[k]-b.summary[k];
 el('delta').innerHTML=values('A − B',delta,true);
 const ds=a.books.map((r,i)=>r[0]-b.books[i][0]), max=Math.max(...ds.map(Math.abs))||1;
 const wins=ds.filter(x=>x<0).length, ties=ds.filter(x=>x===0).length;
 el('score').textContent='A wins '+wins+' · B wins '+(ds.length-wins-ties)+' · Ties '+ties;
 el('books').innerHTML=ds.map((x,i)=>{
  const u=a.books[i],v=b.books[i], width=50*Math.abs(x)/max;
  const bar='<div class="bar" aria-hidden="true"><i style="width:'+width+'%;left:'+(x<0?50-width:50)+'%"></i></div>';
  return '<tr><td>'+data.books[i]+'</td><td>'+fmt(u[0],6)+'</td><td>'+fmt(v[0],6)+'</td><td class="'+tone(x)+'">'+
   sign(x)+fmt(x,6)+'</td><td class="'+tone(x)+'">'+bar+'</td><td>'+u[1]+' / '+v[1]+'</td><td>'+u[2]+' / '+v[2]+'</td></tr>';
 }).join('');
}
for(const s of [A,B]){
 s.innerHTML=data.policies.map(p=>'<option>'+p+'</option>').join('');
 s.onchange=render;
}
A.value=data.a; B.value=data.b;
el('swap').onclick=()=>{[A.value,B.value]=[B.value,A.value];render()};
tabs.forEach(t=>t.onclick=()=>{cap=+t.dataset.cap;render()});
el('source').textContent='decisions.csv · SHA256 '+data.sha256;
render();
</script></body></html>
"""

if __name__ == "__main__":
    main()

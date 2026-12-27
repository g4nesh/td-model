"""Generate an offline replay from the five compact reversal study reports.

    python -m scripts.reversal_explorer reports/reversal-2026-12-27
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from scripts.reversal_score import score
from tdmodel.horizon_metrics import check, read
from tdmodel.trajectory_collect import file_sha

POLICIES = {
    "reversal": "Reversal blend · primary",
    "gap_ratio": "Gap ratio",
    "fusion75_gap_ratio": "75% gap ratio + 25% Qwen",
    "llm": "Qwen3-14B alone",
    "early": "Lowest validation at 20%",
    "exposure": "Fixed exposure rule",
    "reversal_ridge": "Reversal · ridge",
    "reversal_neighbors": "Reversal · neighbors",
    "reversal_interpolate": "Reversal · interpolation",
    "reversal_split": "Reversal · train plus gap",
    "reversal_metadata": "Reversal · recipe only",
    "reversal_validation": "Reversal · without train loss",
    "reversal_no_reuse": "Reversal · without exposure",
    "gap_ridge_no_speed": "Gap ridge · without speed",
    "penalty5": "Reversal + 0.05 × risk",
    "penalty15": "Reversal + 0.15 × risk",
    "fusion25_reversal": "25% reversal + 75% Qwen",
    "fusion50_reversal": "50% reversal + 50% Qwen",
    "fusion75_reversal": "75% reversal + 25% Qwen",
}
BOOKS = {"moby": "Moby Dick", "middle": "Middlemarch"}
ARCH = {"causal_mixer": "Causal mixer", "ema_ssm": "EMA SSM"}


def bundle(root):
    """Cross-check inputs and pass only fields used by the interactive display."""
    plan, issued, gate, trajectories, scores = (
        read(root/(name+".json")) for name in ("plan", "issued", "gate", "trajectories", "scores"))
    check(issued["plan"] == gate["plan"] == file_sha(root/"plan.json")
          and gate["issued"] == file_sha(root/"issued.json"), "Plan or issue hash mismatch")
    check(plan["panels"] == issued["panels"] and issued["predictions"] == gate["predictions"],
          "Forecasts differ from the sealed issue")
    check(gate["rankings"].keys() == POLICIES.keys(), "Unexpected policy roster")
    replay = score(plan, gate, trajectories)
    check(scores["design"] == replay["design"] and len(plan["panels"]) == 32, "Inconsistent study design")
    summary = {}
    for key in ("k1", "k2"):
        summary[key] = {}
        for name in POLICIES:
            row = scores[key][name]
            check(row["retained"] == replay[key][name]["retained"]
                  and math.isclose(row["regret"], replay[key][name]["regret"], abs_tol=1e-12),
                  "Summary disagrees with candidate replay")
            summary[key][name] = [row["retained"], row["regret"]]
    runs, labels = {}, {}
    for panel, ids in sorted(plan["panels"].items()):
        base = plan["rows"][ids[0]]
        passes = 512*base["steps"]//base["train_bytes"]
        labels[panel] = (f"{panel} · {BOOKS[base['dataset']]} · {ARCH[base['architecture']]} · "
                         f"{base['steps']:,} steps · {passes} passes")
        for rid in ids:
            row, observed, prefix = plan["rows"][rid], trajectories[rid], issued["inputs"][rid]
            check(all(observed[k][:5] == prefix[k] for k in ("validation", "train"))
                  and all(row[k] == prefix[k] for k in ("lr", "steps", "train_bytes", "parameters", "schedule")),
                  "Prefix or recipe changed")
            gaps = issued["gaps"][rid]
            check(set(gaps) == {"gap_ratio", "gap_ridge_no_speed"} and all(
                  type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in gaps.values()),
                  "Invalid gap forecasts")
            runs[rid] = dict(lr=row["lr"], steps=row["steps"], seed=row["seed"], size=row["train_bytes"],
                             validation=observed["validation"], train=observed["train"], dense=observed["dense"],
                             forecasts={**gate["predictions"][rid], **{k: {"validation": v} for k, v in gaps.items()}})
    return dict(runs=runs, labels=labels, policies=POLICIES, ranking=gate["rankings"], summary=summary,
                margin=scores["design"]["margin"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args(argv).root
    data = json.dumps(bundle(root), allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    output = root/"explorer.html"
    output.write_text(PAGE.replace("%%DATA%%", data), encoding="utf-8")


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>When early progress reverses · TD Model</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f7f8f5;color:#172c30;font:15px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1110px;margin:auto;padding:32px 24px 56px}
header{padding:10px 0 20px}
h1,h2,p{margin:0}h1{font:normal clamp(32px,5vw,52px)/1.16 Georgia,serif;letter-spacing:-.03em;margin:10px 0}
h2{font-weight:620;font-size:19px;letter-spacing:-.02em}
small,p,.muted{color:#51676b}small{font-size:13px}
.eyebrow{font-size:11px;font-weight:750;letter-spacing:.14em;text-transform:uppercase;color:#036d65}
.box{background:white;padding:20px;border:1px solid #d7dfdb;border-radius:12px;margin-bottom:14px}
.controls{display:grid;grid-template-columns:1.55fr 1fr .65fr;gap:14px;background:#14383c;border:0;color:white}
label{display:block;min-width:0;font-size:13px;font-weight:600}
select,button{font:inherit;border:1px solid #a4b6b7;border-radius:6px;color:#153439;background:white;cursor:pointer}
select{display:block;width:100%;height:40px;font-weight:500;margin-top:6px;padding:0 8px}
button{padding:4px 10px;font-weight:600}
button:hover,button[aria-pressed=true]{background:#e2f3ef;border-color:#017869;color:#00665e}
:focus-visible{outline:3px solid #db9132;outline-offset:2px}
.metrics{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}
.metrics b{display:block;font-weight:560;font-size:25px;line-height:1.3;margin:5px 0}
.row,.legend{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px}
.scroll{overflow-x:auto;margin:12px 0 8px}
table{width:100%;border-collapse:collapse;text-align:right;white-space:nowrap;font-size:14px}
td,th{padding:10px 9px;border-bottom:1px solid #e6ebe8}
th{font-size:12px;color:#435e60;font-weight:630}
th:first-child,td:first-child,td:nth-child(3),th:nth-child(3){text-align:left}
tbody tr:last-child td{border:none}tr.focus{background:#eef7f5}
.flag{color:#a23f1c;font-weight:650}
.plot{margin:12px 0 0;display:block;width:100%;height:270px;touch-action:pan-y}
.legend{justify-content:flex-start;font-size:13px;gap:18px;margin-top:12px}
.legend b{font-weight:600}
input{accent-color:#076f66;width:100%;cursor:pointer;margin:5px 0 14px}
.readout{display:flex;gap:16px;flex-wrap:wrap;font-size:14px;margin:4px 0 12px}
details summary{font-weight:650;cursor:pointer}
footer{font-size:13px;color:#506569;padding:4px 4px}
@media(max-width:800px){.controls,.metrics{grid-template-columns:1fr 1fr}.controls label:first-child{grid-column:1/-1}.box{padding:14px}.plot{height:232px}}
@media(max-width:570px){main{padding:15px 10px 32px}.controls{grid-template-columns:1fr}.box{border-radius:9px}
.metrics b{font-size:21px}.readout,.legend{gap:10px}.legend{font-size:12px}.scroll{margin:12px -4px 8px}
td,th{padding:8px 6px}table{font-size:13px}.plot{height:220px}h2{font-size:17px}}
</style></head>
<body><main>
<header><div class="eyebrow">TD Model &nbsp; / &nbsp; 128 runs &nbsp; / &nbsp; 32 menus</div>
<h1>When early progress reverses</h1>
<p>At 20% of training, which learning rate would you keep? Replay the sealed rankings against all four outcomes.</p></header>
<section class="box controls" aria-label="Replay settings">
<label>Training menu<select id="menu"></select></label>
<label>Ranking policy<select id="policy"></select></label>
<label>Finish per menu<select id="budget"><option value="1">One run</option><option value="2">Two runs</option></select></label></section>
<div class="box metrics" id="metrics" aria-live="polite"></div>
<section class="box">
<div class="row"><h2>Ranking at 20%</h2><small id="setting"></small></div>
<p id="rule"></p>
<div class="scroll" tabindex="0" role="region" aria-label="Candidate rankings">
<table><thead><tr><th>Rank</th><th>Peak rate</th><th>Replay</th><th>At 20%</th><th>Forecast</th><th>Final</th><th>Dense</th><th>Risk</th><th>Overfit?</th></tr></thead>
<tbody id="ranking"></tbody></table></div>
<small id="foot"></small>
</section>
<section class="box">
<div class="row"><h2 id="run"></h2><label><select id="range" aria-label="Plot range"><option value="2">10–100% · detail</option><option value="0">0–100% · full run</option></select></label></div>
<div class="legend"><b style="color:#016b65">━ Validation</b><b style="color:#4a55a7">┄ Training</b><b id="marker" style="color:#b04a1b">◆ Forecast at finish</b><span>Loss in nats per byte</span></div>
<svg class="plot" id="plot" role="img" aria-label="Observed train and validation loss by training progress"></svg>
<label>Inspect training progress<input id="cursor" type="range" min="2" max="20" step="1" value="20"></label>
<div class="readout" id="point" aria-live="polite"></div>
<p id="explain"></p>
</section>
<details class="box"><summary>Compare all policies across 32 menus</summary>
<div class="scroll" tabindex="0"><table><thead><tr><th>Policy</th><th>Best rate retained</th><th>Mean regret</th></tr></thead><tbody id="comparison"></tbody></table></div>
<small>Same number of completions for every policy. Regret is the chosen final loss minus the lowest final loss in that menu. Lower is better.</small></details>
<footer>All runs finished for the audit. The replay uses only recipe details and the first five measurements for ranking and the final validation losses of the retained runs for selection. Exact ties follow the sealed order. Dense validation scores the same models on more windows and never changes the selection. The overfitting flag requires validation loss to rise by more than 0.01 nats per byte after the cutoff while training loss falls. This pattern alone cannot establish its cause. Risk scores are uncalibrated. Two seeds share each of 16 experimental settings.</footer>
<noscript>Enable JavaScript to replay the local study. No network connection is required.</noscript>
</main>
<script id="evidence" type="application/json">%%DATA%%</script>
<script>
"use strict";
const $=id=>document.getElementById(id), D=JSON.parse($("evidence").textContent);
const fmt=x=>x.toFixed(4), rate=id=>D.runs[id].lr.toFixed(5), final=id=>D.runs[id].validation[20];
const gap=x=>x===0?"0.0000":x<.00005?"<0.0001":fmt(x);
const over=r=>r.validation[20]>r.validation[4]+D.margin && r.train[20]<r.train[4];
const options=(id,labels)=>Object.entries(labels).forEach(([value,label])=>$(id).add(new Option(label,value)));
options("menu",D.labels); options("policy",D.policies);
let focusId, forecast, current;
function show(inspect){
 const p=$("policy").value,m=$("menu").value,k=Number($("budget").value);
 const ids=D.ranking[p][m], kept=ids.slice(0,k);
 const pick=kept.reduce((a,b)=>final(a)<=final(b)?a:b), best=Math.min(...ids.map(final));
 const winners=ids.filter(id=>final(id)===best), [hits,mean]=D.summary["k"+k][p];
 focusId=inspect||pick;
 const r=D.runs[focusId], component=p.startsWith("fusion")?(p.endsWith("gap_ratio")?"gap_ratio":"reversal"):p.startsWith("penalty")?"reversal":p;
 current=r; forecast=r.forecasts[component];
 const metric=(name,b,s)=>"<div><small>"+name+"</small><b>"+b+"</b><small>"+s+"</small></div>";
 $("metrics").innerHTML=metric("Chosen rate",rate(pick),"Final loss "+fmt(final(pick)))+
 metric("Best final rate",winners.length===1?rate(winners[0]):winners.length+" tied","Final loss "+fmt(best))+
 metric("Menu regret",gap(final(pick)-best),"Nats per byte")+
 metric("Best retained",hits+" / 32","Mean regret "+gap(mean));
 $("setting").textContent="Seed "+r.seed+" · "+r.size.toLocaleString("en-US")+" training bytes";
 $("rule").textContent=k===1?"Finish the top-ranked run. Select a rate below to inspect it.":"Finish the top two and choose the lower final validation loss. Select a rate to inspect it.";
 $("ranking").innerHTML=ids.map((id,j)=>{
  const row=D.runs[id],f=row.forecasts[component];
  const status=(id===pick?"Chosen":kept.includes(id)?"Retained":"Pruned")+(winners.includes(id)?" · Best":"");
  return '<tr class="'+(id===focusId?"focus":"")+'"><td>'+(j+1)+'</td><td><button aria-pressed="'+(id===focusId)+'">'+rate(id)+'</button></td><td>'+status+
   "</td><td>"+fmt(row.validation[4])+"</td><td>"+(f?fmt(f.validation):"—")+"</td><td>"+fmt(final(id))+"</td><td>"+fmt(row.dense)+
   "</td><td>"+(f&&f.risk!==undefined?f.risk.toFixed(3):"—")+'</td><td class="'+(over(row)?"flag":"")+'">'+(over(row)?"Yes":"No")+"</td></tr>";
 }).join("");
 $("ranking").querySelectorAll("button").forEach((b,j)=>b.onclick=()=>{show(ids[j]);$("ranking").querySelectorAll("button")[j].focus({preventScroll:true})});
 $("foot").textContent="Validation loss in nats per byte. Lower is better. "+(!forecast?"This policy ranks candidates without an endpoint forecast.":component!==p?"Forecast and risk columns show the numerical component before blending or penalties.":"Forecasts use only data available at 20%.")+" Dashes indicate unavailable estimates.";
 $("run").textContent="Rate "+rate(focusId)+" · "+focusId;
 $("marker").hidden=!forecast;
 const change=r.validation[20]-r.validation[4], delta=r.train[20]-r.train[4];
 const signed=x=>(x>0?"+":"")+fmt(x);
 $("explain").textContent="From 20% to finish, validation changed by "+signed(change)+" and training by "+signed(delta)+" nats per byte. "+
 (over(r)?"This meets the overfitting criterion.":"The overfitting criterion was not met.")+
 (forecast?" Forecast minus observed final loss was "+signed(forecast.validation-final(focusId))+".":"");
 $("comparison").innerHTML=Object.entries(D.policies).map(([id,name])=>{
   const [n,g]=D.summary["k"+k][id];
   return '<tr class="'+(id===p?"focus":"")+'"><td>'+name+"</td><td>"+n+" / 32</td><td>"+gap(g)+"</td></tr>";
 }).join("");
 draw();
}
function draw(){
 const r=current, start=Number($("range").value), svg=$("plot"), w=svg.clientWidth, h=svg.clientHeight;
 $("cursor").min=start;
 const index=Math.max(start,Number($("cursor").value)), x=i=>44+(w-65)*(i-start)/(20-start);
 const vals=r.train.slice(start).concat(r.validation.slice(start));
 if(forecast) vals.push(forecast.validation);
 const lo=Math.min(...vals),hi=Math.max(...vals),span=Math.max(.01,hi-lo),y=v=>35+(h-74)*(hi-v)/span;
 const line=(i,c,d)=>'<line x1="'+x(i)+'" x2="'+x(i)+'" y1="23" y2="'+(h-29)+'" stroke="'+c+'" stroke-dasharray="'+d+'"/>';
 const text=(X,Y,t,a="middle")=>'<text x="'+X+'" y="'+Y+'" font-size="12" fill="#51676b" text-anchor="'+a+'">'+t+'</text>';
 let s='<rect x="44" y="23" width="'+(x(4)-44)+'" height="'+(h-52)+'" fill="#ecf4ef"/>';
 for(let n=0;n<=4;n++){
  const v=hi-span*n/4;
  s+='<path d="M44 '+y(v)+' H'+x(20)+'" stroke="#dce4df"/>'+text(36,y(v)+4,v.toFixed(span<.1?3:2),"end");
 }
 for(const i of [start,4,8,12,16,20]) if(i!==2||w>=350)s+=text(x(i),h-7,i*5+"%");
 s+=line(4,"#416562","4 3")+text(x(4),15,"20% cutoff")+line(index,"#94a8a4","2 3");
 for(const [values,color,dash] of [[r.train,"#4a55a7","6 4"],[r.validation,"#016b65","none"]]){
  const points=values.slice(start).map((v,n)=>x(n+start)+","+y(v)).join(" ");
  s+='<polyline points="'+points+'" stroke="'+color+'" fill="none" stroke-width="2.5" stroke-dasharray="'+dash+'"/>'+
     '<circle cx="'+x(index)+'" cy="'+y(values[index])+'" r="4" fill="'+color+'"/>';
 }
 if(forecast)s+='<path d="M0 -6 L6 0 0 6 -6 0 Z" transform="translate('+x(20)+' '+y(forecast.validation)+')" fill="#b04a1b" stroke="white"/>';
 svg.innerHTML=s;
 $("point").innerHTML="<b>"+(index*5)+"% · Step "+(index*r.steps/20)+"</b><span>Validation "+fmt(r.validation[index])+"</span><span>Training "+fmt(r.train[index])+"</span><span>Gap "+fmt(r.validation[index]-r.train[index])+"</span>";
}
for(const id of ["menu","policy","budget"])$(id).onchange=()=>show();
$("range").onchange=$("cursor").oninput=draw;
$("plot").onpointermove=e=>{
 const b=$("plot").getBoundingClientRect(),s=Number($("range").value);
 $("cursor").value=Math.round(s+(20-s)*(e.clientX-b.left-44)/(b.width-65)); draw();
};
window.addEventListener("resize",draw); show();
</script></body></html>"""


if __name__ == "__main__":
    main()

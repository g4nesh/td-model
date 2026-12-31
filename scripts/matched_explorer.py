"""Render a read-only offline view of the audited matched.json summary.

    python -m scripts.matched_explorer [report-directory]
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path

from scripts import matched_report as report
from scripts.check_direct_costs import require


MODELS = {"s640": "SwiGLU · 640 × 8", "g768": "GELU · 768 × 10"}
LABELS = {
    "matched2": "Top two from calibration",
    "matched1": "Top one from calibration",
    "capped1": "Top one with a step cap",
    "capped2": "Top two with step caps",
    "raw2": "Top two by raw validation",
    "prior1": "Fixed rate 0.00175",
    "prior2": "Fixed rates 0.00175 and 0.0031",
    "early1": "Fixed rate 0.00175 at half budget",
    "fixed2": "Fixed pair",
    "wide6": "All six recipes",
}


def _number(item, key):
    value = item[key]
    require(type(value) in (float, int) and isfinite(value), f"Invalid {key}")
    return value


def _contrast(method, ref, key):
    """Keep only display fields and cross-check the gates before giving a verdict."""
    v = method["vs"][key]
    delta = _number(v, "test_delta")
    upper = _number(v, "test_upper")
    require(isclose(delta, method["test_loss"] - ref["test_loss"], abs_tol=1e-12)
            and upper >= delta - 1e-12, "Invalid test comparison")
    result = dict(delta=delta, upper=upper)
    gates = dict(pass_loss=upper < report.MARGIN, zero_margin=upper <= 0)
    for k in ("seconds", "targets", "all_targets"):
        saving = _number(v, k + "_saving")
        require(isclose(saving, 1 - method[k] / ref[k], abs_tol=1e-12), "Invalid savings")
        result[k] = saving
        result[k + "_bound"] = _number(v, k + "_half_upper")
        gates["pass_" + k] = result[k + "_bound"] <= 0
    gates["pass_all"] = gates["pass_seconds"] and gates["pass_targets"] and gates["pass_loss"]
    gates["pass_zero"] = gates["pass_all"] and gates["zero_margin"]
    require(all(v[k] is value for k, value in gates.items()), "Inconsistent comparison verdict")
    return dict(result, strict=gates["pass_zero"], margin=gates["pass_all"])


def build(folder: Path) -> str:
    raw = (folder / "matched.json").read_bytes()
    source = json.loads(raw)
    require(source["primary"] == report.PRIMARY and source["models"] == list(MODELS)
            and source["references"] == list(report.REFERENCES) and source["works"] == report.N
            and source["seeds_per_work_per_model"] == len(report.REPS)
            and source["calibration_books_per_rep"] == 2 and source["one_sided_alpha"] == .05
            and source["margin"] == report.MARGIN and source["charged_policies"] == list(report.CALIBRATED)
            and source["by_model"].keys() == MODELS.keys(), "Unexpected matched design")
    panels, checks = {}, []
    for model in MODELS:
        methods = source["by_model"][model]["methods"]
        require(methods.keys() == LABELS.keys(), "Incomplete policy set")
        panel = panels[model] = {}
        for name, method in methods.items():
            row = {k: _number(method, k) for k in ("seconds", "targets", "all_targets", "test_loss")}
            require(min(row.values()) > 0 and row["all_targets"] >= row["targets"]
                    and method["decisions"] == report.N * len(report.REPS), "Invalid policy means")
            panel[name] = row
        for name, row in panel.items():
            method = methods[name]
            require(method["vs"].keys() == set(report.REFERENCES) - {name}, "Incomplete contrasts")
            row["vs"] = {key: _contrast(method, panel[key], key) for key in method["vs"]}
        checks.extend(panel[report.PRIMARY]["vs"].values())
    require(source["primary_pass_zero"] is all(v["strict"] for v in checks)
            and source["primary_pass"] is all(v["margin"] for v in checks), "Inconsistent joint verdict")
    data = dict(models=MODELS, arms=LABELS, panels=panels, primary=report.PRIMARY,
                refs=report.REFERENCES, charged=report.CALIBRATED, works=report.N,
                margin=report.MARGIN, strict=source["primary_pass_zero"], relaxed=source["primary_pass"],
                hold=bool(source.get("failed_attempts") or source.get("requires_cost_reconciliation")),
                sha=sha256(raw).hexdigest())
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    return PAGE.replace("{{data}}", payload)


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>Checkpoint averaging · TD Model</title>
<style>
*{box-sizing:border-box}
:root{--text:#142a39;--muted:#526674;--line:#d4dddf;--green:#006451;--red:#a13d19;--tint:#e5f3ed}
body{margin:0;background:#f7f8f6;color:var(--text);font:15px/1.45 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1120px;margin:auto;padding:32px clamp(14px,4vw,48px)}
header,.line{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
header{border-top:3px solid var(--text);padding-top:16px}
small,label{font-size:12px;letter-spacing:.06em;font-weight:680;text-transform:uppercase}
h1{font:normal clamp(32px,4.6vw,49px)/1.08 Georgia,serif;letter-spacing:-.035em;margin:18px 0 12px}
h2{font-size:18px;margin:0}#comparison{margin-top:14px}p{margin:5px 0;color:var(--muted)}
#verdict{font-size:20px}#rule{max-width:86ch}
.ok{color:var(--green)}.miss{color:var(--red)}
button,select{font:inherit;color:inherit;cursor:pointer}
button{border:0;background:none;padding:0;text-align:left}
:focus-visible{outline:3px solid #315adc;outline-offset:2px}
#checks,.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin:16px 0}
#checks button,.cards div,select{border:1px solid var(--line);border-radius:8px;background:white;padding:12px}
#checks button{font-size:14px}#checks span,.cards span{display:block}
#checks [aria-pressed=true]{background:var(--tint);box-shadow:inset 0 0 0 1px var(--green);border-color:var(--green)}
#checks button:hover,tbody button:hover{color:var(--green);text-decoration:underline}
#checks b{display:block;margin-top:6px}
section{background:white;padding:18px;border:1px solid var(--line);border-radius:10px;margin:24px 0}
select{max-width:100%;padding:9px;font-size:16px}
.cards{grid-template-columns:repeat(3,1fr);margin:12px 0}
.cards div{background:#f7f8f6;font-size:13px}
.cards strong{display:block;font-size:24px;font-weight:600}
.cards span{color:var(--muted)}
#note,#detail,footer,.legend{font-size:13px;color:var(--muted)}
table{border-collapse:collapse;width:100%;text-align:right;font-size:14px;margin:14px 0}
th,td{padding:9px 8px;border-bottom:1px solid var(--line)}
thead th{font-size:12px;font-weight:600;color:var(--muted)}
th:first-child{text-align:left}
tbody button{font-weight:670;min-height:30px}
tbody small{display:block;font-weight:500;text-transform:none;letter-spacing:0;color:var(--muted)}
tr.focus{background:var(--tint)}tr.base{background:#e7edf3}
.bar{position:relative;height:5px;border-radius:2px;background:#dce3e7;margin-top:4px}
.bar i,.bar b{position:absolute;top:0;height:100%;background:var(--green)}
.bar i.neg{background:var(--red)}.bar b{top:-2px;height:9px;width:1px;background:var(--text)}
footer{border-top:1px solid var(--line);margin-top:24px;padding-top:12px;overflow-wrap:anywhere}
@media(max-width:760px){
 main{padding-top:18px}#checks{grid-template-columns:repeat(2,1fr)}
 section{padding:12px}.cards{grid-template-columns:1fr}
 .cards strong{font-size:21px}.cards div{padding:9px}
 select{width:100%}table,tbody{display:block}thead{display:none}
 tbody tr{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));border-bottom:1px solid var(--line);padding:8px 0}
 th,td{border:0;padding:4px 8px}tbody th{grid-column:1/-1}tbody small{display:inline;margin-left:8px}
 td{text-align:left}td:before{display:block;content:attr(data-label);color:var(--muted);font-size:12px}
}
</style></head>
<body><main>
<header><small>TD Model &nbsp; / &nbsp; Checkpoint averaging</small><span id="sample"></span></header>
<h1>Can two recipes halve the search cost?</h1>
<strong id="verdict"></strong>
<p id="rule">The frozen predictor ranks six recipes by their best validation losses on two calibration books,
considering raw and averaged checkpoints. Its top two must halve GPU time and training targets without
raising mean test loss in all four comparisons. Each decision uses one-sided 95% upper bounds.</p>
<p id="margin"></p>
<nav id="checks" aria-label="Choose a model and reference. Each verdict is for the frozen primary."></nav>
<p class="legend">Choose a comparison above. Model dimensions show width × blocks. Both references use checkpoint averaging.
The fixed pair uses learning rates 0.0002 and 0.0031.</p>
<section aria-label="Selected comparison">
<div class="line"><label for="pick">Compare a method</label><select id="pick"></select></div>
<div aria-live="polite"><h2 id="comparison"></h2><p id="detail"></p>
<div id="metrics" class="cards"></div><p id="note"></p></div>
</section>
<h2>Cost and quality per search</h2>
<p class="legend">Select a policy name to inspect its bounds. The ticks mark 50% savings.
Negative savings mean extra cost. Loss changes are in nats per byte. Lower is better.</p>
<table aria-label="All policies against the selected baseline"><thead><tr>
<th scope="col">Policy</th><th>GPU seconds</th><th>Time saved</th><th>Training targets saved</th>
<th>Test loss</th><th>Loss change</th><th>95% upper</th></tr></thead><tbody id="rows"></tbody></table>
<footer><p id="basis"></p>
<p>Two paired seeds are averaged within each work before inference. Bounds are conditional on the calibration books.
Only the joint primary test supports the main claim. Individual comparisons and other policies are exploratory.</p>
<p>GPU time covers trials, scoring, selection and test evaluation on a ready device. Provisioning, preflight, auditing
and archiving are outside these estimates. These are means, so an individual search can still lose quality.</p>
<p id="source"></p></footer>
<noscript>Enable JavaScript to view these local comparisons.</noscript>
</main><script type="application/json" id="data">{{data}}</script>
<script>
const el=id=>document.getElementById(id), d=JSON.parse(el('data').textContent);
const names=Object.keys(d.arms), refs=d.refs, primary=d.primary;
let model=Object.keys(d.models)[0], ref=refs[0], name=primary;
const fmt=(x,n=2)=>x!==0&&Math.abs(x)<.5*10**(-n)?x.toExponential(2):x.toFixed(n);
const signed=(x,n=5)=>(x>0?'+':'')+fmt(x,n);
const pct=x=>fmt(100*x,1)+'%';
const count=x=>x.toLocaleString('en-US',{maximumFractionDigits:1});
const status=ok=>d.hold?'Cost review pending':ok?'Pass':'Miss';
const role=k=>k===primary?'Frozen primary':refs.includes(k)?'Reference':'Exploratory';
el('sample').textContent=d.works+' works · 2 seeds · 2 Transformers';
el('verdict').className=d.strict&&!d.hold?'ok':'miss';
el('verdict').textContent=d.hold?'Cost review pending · no savings claim':
    d.strict?'Strict test passed across both models':'Strict test failed to establish 50% savings without a loss increase';
el('margin').textContent=d.hold?'Failed attempts require cost reconciliation before interpreting the results.':
    'Separate test with a loss bound below +'+d.margin+' nats per byte · '+status(d.relaxed);
el('basis').textContent='Calibration and fitting included for '+d.charged.join(', ')+
    '. Each pays for two calibration books across '+d.works+' searches per model and seed. The other policies use fixed recipes.';
el('source').textContent='matched.json · SHA-256 '+d.sha;
function draw(){
    const panel=d.panels[model], a=panel[name], b=panel[ref], v=a.vs[ref];
    el('checks').innerHTML=Object.keys(d.models).flatMap(m=>refs.map(r=>{
        const pass=d.panels[m][primary].vs[r].strict;
        return `<button data-model="${m}" data-ref="${r}" aria-pressed="${m===model&&r===ref}">
            ${d.models[m]}<span>${d.arms[r]}</span><b class="${pass&&!d.hold?'ok':'miss'}">${primary} · ${status(pass)}</b></button>`;
    })).join('');
    el('pick').innerHTML=names.filter(k=>k!==ref).map(k=>`<option value="${k}">${k} · ${d.arms[k]}</option>`).join('');
    el('pick').value=name;
    el('comparison').textContent=`${name} vs ${ref} · ${d.models[model]}`;
    el('detail').textContent=role(name)+' · '+(d.charged.includes(name)?'Calibration included':'No calibration')+
        ' · Strict comparison · '+status(v.strict);
    const card=(title,value,pair,bound,ok)=>`<div>${title}<strong class="${ok?'ok':'miss'}">${value}</strong>
        <span>${pair}</span>Upper bound ${bound}</div>`;
    el('metrics').innerHTML=card('GPU time saved',pct(v.seconds),fmt(a.seconds)+' vs '+fmt(b.seconds)+' s',
        signed(v.seconds_bound,3)+' s',v.seconds_bound<=0)+
        card('Training targets saved',pct(v.targets),count(a.targets)+' vs '+count(b.targets),
        signed(v.targets_bound,1)+' targets',v.targets_bound<=0)+
        card('Test loss change',signed(v.delta),fmt(a.test_loss,5)+' vs '+fmt(b.test_loss,5),
        signed(v.upper)+' nats/byte',v.upper<=0);
    el('note').textContent='Each upper bound must be ≤ 0. Cost bounds subtract half the reference. Loss subtracts the full reference. '+
        'Counting evaluation too, total target savings are '+pct(v.all_targets)+' (upper bound '+signed(v.all_targets_bound,1)+' targets).';
    const lo=Math.min(0,...names.flatMap(k=>k===ref?[]:[panel[k].vs[ref].seconds,panel[k].vs[ref].targets]));
    const pos=x=>100*(x-lo)/(1-lo);
    const bar=x=>`${pct(x)}<div class="bar" aria-hidden="true"><i class="${x<0?'neg':''}"
        style="left:${pos(Math.min(0,x))}%;width:${Math.abs(pos(x)-pos(0))}%"></i><b style="left:${pos(.5)}%"></b></div>`;
    el('rows').innerHTML=names.map(k=>{
        const row=panel[k], u=row.vs[ref];
        const id=u?`<button data-id="${k}" aria-pressed="${k===name}">${k}</button>`:k;
        return `<tr class="${k===ref?'base':k===name?'focus':''}"><th scope="row">${id}<small>${k===ref?'Selected reference':role(k)}</small></th>
        <td data-label="GPU seconds">${fmt(row.seconds)}</td><td data-label="Time saved">${u?bar(u.seconds):'—'}</td>
        <td data-label="Training targets saved">${u?bar(u.targets):'—'}</td><td data-label="Test loss">${fmt(row.test_loss,5)}</td>
        <td data-label="Loss change">${u?signed(u.delta):'—'}</td><td data-label="95% upper">${u?signed(u.upper):'—'}</td></tr>`;
    }).join('');
}
el('checks').onclick=e=>{
    const btn=e.target.closest('button');
    if(!btn)return;
    model=btn.dataset.model;ref=btn.dataset.ref;
    if(name===ref)name=primary;
    draw();el('checks').querySelector('[aria-pressed=true]').focus();
};
el('pick').onchange=()=>{name=el('pick').value;draw()};
el('rows').onclick=e=>{
    if(!e.target.dataset.id)return;
    name=e.target.dataset.id;draw();el('pick').focus();
};
draw();
</script></body></html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=report.OUT)
    folder = parser.parse_args().folder
    dest = folder / "explorer.html"
    dest.write_text(build(folder), encoding="utf-8")
    print(dest)

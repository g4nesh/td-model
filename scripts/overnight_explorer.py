"""Offline cost and uncertainty explorer for the verified Transformer study."""
import json
from scripts.overnight_report import OUT
from scripts.overnight_queue import read

TEMPLATE = """<!doctype html>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>When does a smaller search pay off?</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#faf9f4;color:#192c36;font:16px/1.48 system-ui,sans-serif}
main{max-width:1010px;margin:auto;padding:42px 22px 75px}
h1,h2{font-family:Georgia,serif;line-height:1.12;font-weight:500;letter-spacing:-.025em}
h1{font-size:clamp(32px,5vw,52px);margin:20px 0 10px}h2{font-size:28px;margin:32px 0 10px}
p{max-width:74ch}small,footer{color:#516269;font-size:14px}header{color:#006c70;letter-spacing:.11em;font-size:12px;font-weight:700}
form,.stats{display:flex;gap:15px;flex-wrap:wrap;padding:20px 0;border-block:1px solid #ccd4d1;margin:25px 0}
label,.stats>div{flex:1;min-width:165px;color:#435761;font-size:14px}
select,input{display:block;width:100%;background:white;border:1px solid #b4c1bf;padding:9px;margin-top:5px;border-radius:5px;font:inherit;color:#192c36}
strong{display:block;font-size:29px;color:#006c70;font-weight:600;font-variant-numeric:tabular-nums}
table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
td,th{text-align:right;white-space:nowrap;padding:10px 8px;border-bottom:1px solid #d6dfdd}
th:first-child,td:first-child{text-align:left}th{color:#475b66;font-weight:600}tr.chosen{background:#ddf0eb}tr.ref{background:#eee9df}
.scroll{overflow:auto}#decision{border-left:4px solid #006c70;padding:8px 14px;background:#eef3ee}footer{margin-top:36px}
</style>
<main>
<header>TD MODEL &nbsp; / &nbsp; TRAINING DYNAMICS &nbsp; / &nbsp; 24 HELD-OUT WORKS</header>
<h1>When does a smaller search pay off?</h1>
<p>Choose a tuning task and a reference search. Each result includes training from scratch on the selected recipe and evaluating its final test loss. Lower loss is better.</p>
<form onsubmit="return false">
<label>Candidate menu<select id="menu"><option value="optimizer">Optimizer and rate</option><option value="rate">Rate only</option></select></label>
<label>Training horizon<select id="task"><option value="fixed">1,600 updates</option><option value="flex">Learn when to stop</option></select></label>
<label>Compare with<select id="reference"></select></label>
<label>Future searches<input type="number" min="1" step="1" max="1000000" id="count" value="48"></label></form>
<h2 id="title"></h2><p id="decision"></p>
<div class="stats">
<div>Warm time saved<strong id="time"></strong></div><div>Training targets saved<strong id="targets"></strong></div>
<div>Test loss difference<strong id="loss"></strong></div><div>Adjusted upper bound<strong id="bound"></strong></div>
</div>
<p id="pair"></p>
<h2>What changes if you start from scratch?</h2>
<p id="cost"></p>
<small>The estimate charges this one use case for all 576 development fits and controller fitting. It assumes a similar mix of future searches. Costs use $4.39 per two-device hour. Older predictor research, idle time and storage are excluded.</small>
<h2>All live policies on this menu</h2>
<p>Rows are sorted by total time. Green identifies the preselected challenger. The other experimental rows are exploratory. Differences use the reference selected above.</p>
<div class="scroll"><table><thead><tr><th>Policy</th><th>Search s</th><th>Retrain + test s</th><th>Total s</th><th>Targets M</th><th>Test loss</th><th>Δ loss</th></tr></thead><tbody id="body"></tbody></table></div>
<footer>Two causal byte Transformers, three fresh deployment seeds per choice, 24 books per menu. The independent unit for uncertainty is a book. One-sided 98.75% bounds cover four planned claims using Bonferroni adjustment. Time is synchronized single-device wall time. Targets count training only. No language-model API calls were made.</footer>
</main>
<script>
const D=PAYLOAD, el=id=>document.getElementById(id), pct=x=>(100*x).toFixed(1)+'%', signed=x=>(x>0?'+':'')+x.toFixed(5);
function render(){
 const menu=el('menu').value, task=el('task').value, h=D.summary[menu], claim=D.claims[menu][task];
 const refs=Object.keys(claim.vs), old=el('reference').value;
 el('reference').replaceChildren(...refs.map(x=>new Option(D.labels[x],x)));
 el('reference').value=refs.includes(old)?old:refs.at(-1);
 const ref=el('reference').value, name=claim.winner, a=h[name], b=h[ref], v=a.vs[ref];
 const put=(k,t)=>el(k).textContent=t;
 put('title',name+' vs. '+D.labels[ref]);
 put('decision',(claim.family_pass?'Passed':'Did not pass')+' the full criterion for this task. Every required comparison must bound loss increase below +0.005 nats per byte and show at least 50% savings in both time and training targets.');
 put('time',pct(v.seconds_saving));put('targets',pct(v.targets_saving));put('loss',signed(v.test_delta));put('bound',signed(v.family_test_upper));
 put('pair','Mean test loss was '+a.test_loss.toFixed(5)+' vs. '+b.test_loss.toFixed(5)+' nats per byte. The ordinary paired 95% interval for the difference was ['+v.test_ci95.map(signed).join(', ')+']. Across books the challenger won '+v.wins+', tied '+v.ties+' and lost '+v.losses+'.');
 const n=Math.min(1000000,Math.max(1,Math.round(+el('count').value||1))), setup=D.setup, total=setup+n*a.total_s, delta=b.total_s-a.total_s, half=.5*b.total_s-a.total_s;
 put('cost','At '+n.toLocaleString()+' searches, the estimated time saving including development is '+pct(1-total/(n*b.total_s))+'. '+(delta>0?'Time breaks even after '+Math.ceil(setup/delta).toLocaleString()+' searches. ':'There is no time break-even. ')+(half>0?'Reaching 50% requires about '+Math.ceil(setup/half).toLocaleString()+' searches on these point estimates.':'This policy never reaches 50% on the observed means once development is included.'));
 el('body').replaceChildren();
 for(const [k,r] of Object.entries(h).sort((a,b)=>a[1].total_s-b[1].total_s)){
 const tr=el('body').insertRow();tr.className=k===name?'chosen':k===ref?'ref':'';
 for(const s of [k,r.search_s.toFixed(2),r.deployment_s.toFixed(2),r.total_s.toFixed(2),(r.total_targets/1e6).toFixed(3),r.test_loss.toFixed(5),signed(r.vs[ref].test_delta)])tr.insertCell().textContent=s;
 }}
document.querySelector('form').addEventListener('input',render);render();
</script>"""


def main():
    account = read(OUT/"compute.json")
    summary = read(OUT/"combined.json")
    for panel in summary.values():
        for m in panel.values():
            for v in m["vs"].values():
                del v["bootstrap"]
    payload = dict(summary=summary, claims=read(OUT/"independent.json"),
                   setup=account["compute"]["development"]["device_seconds"]+2*account["cv_seconds"],
                   labels=dict(gp6="Six-fit GP-EI", reuse6="Six-fit reuse", patience6="Six with patience"))
    data = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    (OUT/"explorer.html").write_text(TEMPLATE.replace("PAYLOAD", data))


if __name__ == "__main__":
    main()

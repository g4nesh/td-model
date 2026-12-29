"""Build the self-contained search comparison. Run with Python 3, no packages."""
from hashlib import sha256
import json
from math import isclose
from pathlib import Path


HERE = Path(__file__).resolve().parent
LABELS = dict(
    blend50="Frozen 50/50 blend", qwen="Qwen ranking", grid="Fixed grid",
    grid_full="Sequential grid", rp_local="Local retrieval", reversal_split="Split forecast",
    blend25="25% retrieval", blend75="75% retrieval", winner_hedge="Keep each winner",
    minimax="Minimize worst rank", reuse_gate="Switch by reuse", reuse_low="Protect lowest rate",
    slate_qwen="Fixed groups · Qwen", slate_rp_local="Fixed groups · retrieval",
    slate_reversal_split="Fixed groups · split", slate_blend50="Fixed groups · blend",
    slate_early="Fixed groups · early loss", reuse_32="Rate rule · exploratory",
)


def read(path):
    return json.loads(path.read_bytes())


def panel(data, books, size, cap, grid):
    rows = {}
    for p, item in data.items():
        a = item["average"]
        fits = a["targets"] / (6400 * 512)
        if (p not in LABELS or item["contexts"] != len(books) * (4 if size == "pooled" else 2)
                or set(item["by_book"]) != set(books) or not 0 < fits <= cap
                or not isclose(a["usd"], (a["search_s"] + a["deploy_s"]) * 4.39 / 7200)):
            raise ValueError(f"Invalid panel for {p}, {size}, {cap}")
        rows[p] = dict(loss=a["test"], usd=a["usd"], seconds=a["total_s"], fits=fits,
                       tokens=a["input_tokens"] + a["output_tokens"], over=item["over_reserve_count"])
    intervals = {}
    for ref in ("qwen", grid):
        pair = data["blend50"]["paired"][ref]
        if not isclose(rows["blend50"]["loss"] - rows[ref]["loss"], pair["delta"], abs_tol=1e-12):
            raise ValueError(f"Paired loss mismatch for {ref}")
        intervals[ref] = pair["bootstrap95"]
    return dict(rows=rows, ci=intervals)


def collect(root):
    output = {}
    for name in ("main", "pair0", "scale", "limits"):
        path = root / name / "summary.json"
        if name == "limits":
            path = root / "limits.json"
            if not path.exists():
                path = root / "limits/limits.json"
        elif name == "pair0" and not (root / "scale/summary.json").exists():
            continue
        if name != "main" and not path.exists():
            continue
        report = read(path)
        d = report["design"]
        limited = name == "limits"
        if (d["width"] != (512 if name == "scale" else 320) or d["reserve"] != 110
                or d["primary"] != "blend50" or (not limited and d["cap"] != 600)):
            raise ValueError(f"Unexpected protocol in {path}")
        if not limited:
            digest = sha256(path.with_name("decisions.json").read_bytes()).hexdigest()
            if digest != report["decisions_sha256"]:
                raise ValueError(f"Decision hash mismatch in {path}")
        grid = "grid_full" if limited else "grid"
        books = sorted(d["books"])
        series = {}
        for cap in d["limits"] if limited else [12]:
            series[cap] = {}
            for size in ("pooled", "60000", "180000"):
                x = report["panels"][size]
                series[cap][size] = panel(x[str(cap)] if limited else x, books, size, cap, grid)
        output[name] = dict(series=series, grid=grid, books=books)
    for name, ref in (("limits", "main"), ("scale", "pair0")):
        if name in output and output[name]["books"] != output[ref]["books"]:
            raise ValueError(f"Mismatched books in {name}")
    return output


HTML = r"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>Experimental search · TD Model</title>
<style>
*{box-sizing:border-box}[hidden]{display:none!important}body{margin:0;background:#faf9f5;color:#1c313b;font:15px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1100px;margin:auto;padding:34px 4vw 48px}header{border-top:4px solid #116962;padding-top:16px}
h1{font:normal clamp(31px,4vw,47px)/1.1 Georgia,serif;letter-spacing:-.03em;margin:10px 0}
h2{font-size:16px;margin:0}p{margin:5px 0;color:#4a5e65}small,label{display:block;font-size:12px;font-weight:650;letter-spacing:.04em}
small{color:#116962;letter-spacing:.14em}nav,section,.line{display:flex;gap:16px;align-items:center;flex-wrap:wrap}
nav{margin:24px 0 10px}select{display:block;font:inherit;font-size:14px;font-weight:500;margin-top:4px;color:inherit;border:1px solid #bac7c4;border-radius:5px;background:white;padding:8px;max-width:100%}
section{background:white;margin:14px 0 20px;border:1px solid #d4dddb;border-radius:9px;align-items:stretch}
figure{margin:0;padding:20px;flex:2 1 510px;min-width:0}.line{justify-content:space-between}
aside{background:#eef4f1;padding:21px;flex:1 1 275px;border-radius:8px}#contrasts div{border-top:1px solid #cddad6;padding-top:10px;margin-top:11px}
aside b{font-size:24px;font-weight:550;letter-spacing:-.02em}svg{width:100%;display:block}svg text{font:13px system-ui;fill:#455961}
.note,aside p,footer{font-size:13px}#key{display:flex;flex-wrap:wrap;gap:4px 16px;font-size:13px;font-weight:630}
.table{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px;white-space:nowrap}
th,td{padding:8px 10px;text-align:right;border-bottom:1px solid #d6dfdc}th{font-size:12px;color:#50626b}
td:first-child,th:first-child{text-align:left;padding-left:4px}#table tr:first-child td{background:#e3f0ec}
tbody tr:hover{background:#efeee7}footer{margin-top:24px;border-top:1px solid #93aaa6;padding-top:14px;color:#50626b}
summary{cursor:pointer;font-weight:600;padding:12px 0}details{margin-top:5px}
@media(max-width:620px){main{padding:20px 14px}figure{padding:12px 8px}nav{gap:10px}svg text{font-size:16px}.line{gap:6px}section{gap:0}}
</style>
<main>
<header><small>TD MODEL &nbsp; / &nbsp; SEARCH EXPERIMENTS</small>
<h1>What does a better ranking buy?</h1>
<p>Compare fresh-seed test loss, replay cost and Qwen3-32B tokens per search context.</p></header>
<nav aria-label="Experiment">
<label>Study<select id="study"></select></label>
<label>Training bytes<select id="size"><option value="pooled">Both sizes</option><option value="60000">60,000</option><option value="180000">180,000</option></select></label>
<label id="budget">Search ceiling<select id="cap"></select></label>
<label>Add a strategy<select id="extra"></select></label></nav>
<p id="scope" class="note" aria-live="polite"></p>
<section><figure><div class="line"><h2>Test loss · nats per byte</h2>
<select aria-label="Horizontal axis" id="axis"><option value="usd">Estimated USD</option><option value="tokens">Qwen tokens</option></select></div>
<p class="note">Lower and farther left is better. Axes adapt and marks can overlap.</p>
<svg viewBox="0 0 550 260" role="img" aria-label="Mean test loss against cost or tokens. Exact values follow in the table." id="plot"></svg>
<figcaption id="key"></figcaption></figure>
<aside aria-live="polite"><h2>Frozen blend minus control</h2><p>Negative means lower test loss.</p><div id="contrasts"></div>
<p class="note" id="uncertainty"></p></aside></section>
<div class="line"><h2>Per-context means</h2><p class="note">Tokens include both input and output.</p></div>
<div id="table"></div><details><summary id="more"></summary><div id="other"></div></details>
<footer><p id="method"></p><p>One fit uses 6,400 updates of 512 byte targets. Fit counts cover search alone. Estimated charges include search, one fresh fit and testing at $4.39 per 7,200 A100 seconds. They exclude cold starts and idle time. The separate fit and test allowance is 110 seconds.</p>
<p>Each context combines a work, training size and seed. Averages weight works equally. The two sizes share validation and test text but differ in training content and reuse. This study varies learning rates for one byte mixer architecture.</p></footer>
</main>
<script>
const data=__DATA__,names=__LABELS__,el=id=>document.getElementById(id);
const datasets={main:"Six works · width 320",pair0:"Matched pair · width 320",scale:"Matched pair · width 512",limits:"New seeds · budget replay"};
const color=["#006a62","#a3421d","#294d87","#7e5192"],symbol=["●","◆","■","▲"];
const number=n=>Math.round(n).toLocaleString("en-US"),signed=n=>(n<0?"−":n>0?"+":"")+Math.abs(n).toFixed(5);
function options(id,entries,active){
 el(id).innerHTML=entries.map(([key,title])=>'<option value="'+key+'">'+title+'</option>').join("");
 el(id).value=String(active);
}
function draw(rows,ids){
 const axis=el("axis").value, values=ids.map(p=>rows[p]), x=values.map(r=>r[axis]), y=values.map(r=>r.loss);
 const left=axis==="tokens"?0:Math.min(...x), bottom=Math.min(...y);
 const dx=Math.max(...x)-left||1, dy=Math.max(...y)-bottom||1;
 const X=f=>82+426*f,Y=f=>212-188*f, fmt=v=>axis==="tokens"?number(v):"$"+v.toFixed(4);
 let svg="";
 for(let k=0;k<=4;k++){
  const f=k/4;
  svg+='<path stroke="#e1e8e6" d="M70 '+Y(f)+'H530 M'+X(f)+' 14V222"/>';
  svg+='<text x="65" y="'+(Y(f)+5)+'" text-anchor="end">'+(bottom+dy*f).toFixed(4)+'</text>';
  svg+='<text x="'+X(f)+'" y="245" text-anchor="middle">'+fmt(left+dx*f)+'</text>';
 }
 const marks=['<circle r="8"/>','<path d="M0 -9L9 0L0 9L-9 0Z"/>','<rect x="-7" y="-7" width="14" height="14"/>','<path d="M0 -8L8 7H-8Z"/>'];
 for(let j=ids.length-1;j>=0;j--){
  const r=values[j];
  svg+='<g fill="'+color[j]+'" stroke="white" stroke-width="1.6" transform="translate('+X((x[j]-left)/dx)+' '+Y((y[j]-bottom)/dy)+')"><title>'+names[ids[j]]+' · '+r.loss.toFixed(5)+' · '+fmt(r[axis])+'</title>'+marks[j]+'</g>';
 }
 el("plot").innerHTML=svg;
 el("key").innerHTML=ids.map((p,i)=>'<span style="color:'+color[i]+'">'+symbol[i]+' '+names[p]+'</span>').join("");
}
function table(rows,ids,highlight){
 return '<div class="table"><table><thead><tr><th>Strategy</th><th>Test loss</th><th>USD</th><th>Seconds</th><th>Tokens</th><th>Fits</th></tr></thead><tbody>'+
 ids.map((p,i)=>{
  const r=rows[p],label=highlight?'<b style="color:'+color[i]+'">'+symbol[i]+' '+names[p]+'</b>':names[p];
  return '<tr><td>'+label+'</td><td>'+r.loss.toFixed(5)+'</td><td>'+r.usd.toFixed(5)+'</td><td>'+r.seconds.toFixed(1)+'</td><td>'+number(r.tokens)+'</td><td>'+r.fits.toFixed(1)+'</td></tr>';
 }).join("")+'</tbody></table></div>';
}
function render(){
 const key=el("study").value,d=data[key],limit=key==="limits",paired=d.books.length===2;
 const cap=el("cap").value,size=el("size").value,{rows,ci}=d.series[cap][size],n=d.books.length;
 const ids=["blend50","qwen",d.grid],extra=el("extra").value;
 if(extra)ids.push(extra);
 const other=Object.keys(rows).filter(k=>!ids.includes(k)).sort((a,b)=>rows[a].loss-rows[b].loss);
 const over=Object.values(rows).reduce((n,r)=>n+r.over,0);
 el("scope").textContent=n+" works · "+n*(size==="pooled"?4:2)+" contexts · "+cap+"-fit ceiling · 600 A100 seconds for search · "+over+" policy decisions over the final-fit allowance";
 draw(rows,ids);
 el("contrasts").innerHTML=["qwen",d.grid].map(p=>{
  const a=rows.blend50,b=rows[p],usd=100*(a.usd/b.usd-1);
  const widthGap=k=>{const panel=data[k].series[12][size].rows;return signed(panel.blend50.loss-panel[p].loss)};
  return '<div>'+names[p]+'<br><b>'+signed(a.loss-b.loss)+'</b> nats/byte'+
   (paired?'<p>320: '+widthGap("pair0")+' · 512: '+widthGap("scale")+'</p>':'<p>95% interval ['+ci[p].map(signed).join(", ")+']</p>')+
   '<p>'+(usd>0?'+':'')+usd.toFixed(1)+'% cost · '+(a.tokens<b.tokens?'−':'+')+number(Math.abs(a.tokens-b.tokens))+' tokens</p></div>';
 }).join("");
 el("uncertainty").textContent=paired?"Only Bleak House and Jane Eyre. Compare widths on this pair only.":"Descriptive paired bootstrap over six works. Two share an author. No adjustment for multiple comparisons.";
 el("table").innerHTML=table(rows,ids,true);
 el("more").textContent="Other strategies ("+other.length+") · sorted by observed loss";
 el("other").innerHTML=table(rows,other,false);
 el("method").textContent=limit?"Exploratory replay with new deployment seeds. Qwen still saw the 12-fit prompt. Only whole 2.4-fit rounds count, so equal caps can leave different amounts unused. The sequential grid uses every fit. The rate rule uses up to ten fits and was chosen after inspecting four works.":"Qwen proposes four rates at a time. The frozen rule averages retrieval and split ranks at 20% progress and promotes two. The fixed grid trains twelve rates. Fixed groups remove proposal feedback.";
}
function study(){
 const d=data[el("study").value],caps=Object.keys(d.series);
 options("cap",caps.map(k=>[k,k+" fits"]),"12");
 el("budget").hidden=caps.length===1;
 const ids=Object.keys(d.series[12].pooled.rows).filter(k=>!["qwen","blend50",d.grid].includes(k));
 options("extra",[["","None"],...ids.map(k=>[k,names[k]])],"");
 render();
}
options("study",Object.keys(data).map(k=>[k,datasets[k]]),"main");
el("study").onchange=study;
for(const id of ["size","cap","axis","extra"])el(id).onchange=render;
study();
</script></html>
"""


def build(root=HERE):
    def encode(value):
        return json.dumps(value, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return HTML.replace("__DATA__", encode(collect(root))).replace("__LABELS__", encode(LABELS))


if __name__ == "__main__":
    (HERE / "explorer.html").write_text(build(), encoding="utf-8")

"""Audit and summarize a complete, prospectively locked architecture-transfer grid.

CPU only. Usage: python -m scripts.architecture_results ROOT REPORT_DIR
Writes fresh metrics.json, audit.json and replay.html; never fits a predictor or
loads checkpoints. Four recipe groups support descriptive comparisons only.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import hashlib
import itertools
import json
from pathlib import Path
import re
import time

import numpy as np
from tdmodel import horizon_metrics as hm

CELLS = {"transformer_small": "Control", "transformer_large": "Size only",
         "gru_small": "Architecture only", "gru_large": "Size and architecture"}
REQUIRED = {"run_id", "cell", "seed", "recipe", "steps", "lr", "wd", "schedule", "params"}
COMPARISONS = (("blend", "anchor"), ("donor_curve", "blend"))


def timestamp(value):
    value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    hm.check(value.utcoffset() is not None, "Receipt timestamp lacks a timezone")
    return value


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def validate_plan(plan):
    hm.check(isinstance(plan, list) and len(plan) == 64, "Expected the complete 64-run plan")
    ids, recipes, rate_recipes, groups, counts = set(), {}, {}, defaultdict(list), {}
    for r in plan:
        hm.check(isinstance(r, dict) and REQUIRED <= set(r), "Missing plan fields")
        rid = r["run_id"]
        hm.check(isinstance(rid, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", rid)
                 and rid not in ids, "Unsafe or duplicate run ID")
        ids.add(rid)
        hm.check(r["cell"] in CELLS and r["schedule"] in ("flat", "cosine"), "Unknown cell or schedule")
        hm.check(isinstance(r["recipe"], str) and r["recipe"], "Invalid recipe")
        hm.check(type(r["seed"]) is int and r["seed"] >= 0 and type(r["steps"]) is int
                 and r["steps"] >= 100, "Invalid seed or horizon")
        hm.check(hm.number(r["lr"]) and r["lr"] > 0 and hm.number(r["wd"]) and r["wd"] >= 0,
                 "Invalid learning rate or weight decay")
        hm.check(type(r["params"]) is int and r["params"] > 0, "Invalid declared parameter count")
        hm.check(counts.setdefault(r["cell"], r["params"]) == r["params"], "Parameter count changes within cell")
        config = r["lr"], r["wd"], r["steps"]
        hm.check(recipes.setdefault(r["recipe"], config) == config and
                 rate_recipes.setdefault(r["lr"], r["recipe"]) == r["recipe"], "Recipe/LR binding changes across cells")
        groups[r["cell"], r["recipe"], r["schedule"]].append(r)
    hm.check(len(recipes) == 4 and len(rate_recipes) == 4, "Expected four distinct target LR recipes")
    hm.check(len({r["steps"] for r in plan}) == 1, "Architecture cells must share a training horizon")
    hm.check(set(groups) == set(itertools.product(CELLS, recipes, ("flat", "cosine"))), "Incomplete cell grid")
    for cell, recipe, schedule in groups:
        rows = groups[cell, recipe, schedule]
        hm.check(len(rows) == 2 and len({r["seed"] for r in rows}) == 2, "Each cell/recipe/schedule needs two seeds")
        other = groups[cell, recipe, "flat" if schedule == "cosine" else "cosine"]
        hm.check({r["seed"] for r in rows} == {r["seed"] for r in other}, "Schedule pair changes seeds")
    return sorted(plan, key=lambda r:r["run_id"])


def evaluate(root):
    started = time.perf_counter()
    root = Path(root).resolve()
    hashes, total_bytes = {}, 0

    def hashed(path, expected=None):
        nonlocal total_bytes
        path = Path(path)
        key = str(path.relative_to(root))
        if key not in hashes:
            hashes[key] = sha(path)
            total_bytes += path.stat().st_size
        if expected is not None:
            hm.check(isinstance(expected, str) and re.fullmatch(r"[0-9a-f]{64}", expected)
                     and hashes[key] == expected, f"SHA256 mismatch: {key}")
        return hashes[key]

    def read(path):
        hashed(path)
        return hm.read(path)

    plan = validate_plan(read(root/"plan.json"))
    manifest = read(root/"forecasts/manifest.json")
    methods, roles = manifest["methods"], manifest["roles"]
    hm.check(isinstance(methods, list) and methods and all(isinstance(m, str) and m for m in methods)
             and len(methods) == len(set(methods)), "Invalid method list")
    hm.check(isinstance(roles, dict) and set(roles) == set(methods)
             and all(isinstance(v, str) and v for v in roles.values()), "Each method needs its recorded role")
    hm.check({m for pair in COMPARISONS for m in pair} <= set(methods), "Missing prechosen comparison methods")
    lock = read(root/"forecasts/lock.json")
    locked = timestamp(lock["locked_utc"])
    for filename in ("manifest.json", "parameters.json", "predictions.jsonl"):
        hashed(root/"forecasts"/filename, lock[filename])
    hashed(root/"plan.json", manifest["plan_sha256"])
    lock_hash = hashes["forecasts/lock.json"]
    ids = {r["run_id"] for r in plan}
    hm.check(set(manifest["prefix_sha256"]) == ids, "Incomplete prefix binding map")
    attempt_presence = {}
    for stage in ("prefix", "outcomes"):
        folder = root/stage
        hm.check(not list(folder.glob("*.failed.json")), f"Failed {stage} attempts require explicit review")
        found = {p.stem for p in folder.glob("*.json") if not p.name.endswith((".attempt.json", ".failed.json"))}
        hm.check(found == ids, f"Incomplete or unexpected {stage} results; no dropping permitted")
        attempted = {p.name.removesuffix(".attempt.json") for p in folder.glob("*.attempt.json")}
        hm.check(not attempted or attempted == ids, f"Incomplete {stage} attempt receipts")
        attempt_presence[stage] = len(attempted)
    curves, prefixes, rows, elapsed, starts, ends, checkpoints = [], {}, [], defaultdict(float), [], [], set()
    prefix_time_checks = 0
    prefix_elapsed, prefix_elapsed_records = defaultdict(float), 0
    for r in plan:
        rid = r["run_id"]
        pp, op = root/"prefix"/(rid+".json"), root/"outcomes"/(rid+".json")
        hashed(pp, manifest["prefix_sha256"][rid])
        prefix, outcome = read(pp), read(op)
        for stage, record in (("prefix", prefix), ("outcomes", outcome)):
            hm.check(record.get("status") == "completed" and all(k in record and type(record[k]) is type(v)
                     and record[k] == v for k, v in r.items()), f"{stage}/plan mismatch: {rid}")
            if attempt_presence[stage]:
                attempt = read(root/stage/(rid+".attempt.json"))
                hm.check(set(r) | {"started_utc"} <= set(attempt), "Incomplete attempt receipt fields")
                hm.check(all(k in record and type(record[k]) is type(v) and record[k] == v for k,v in attempt.items()),
                         f"Attempt/result mismatch: {rid}")
        ps = [0, r["steps"]//100, r["steps"]//40, r["steps"]//20]
        hm.check(prefix.get("prefix_steps") == ps and isinstance(prefix.get("prefix"), list)
                 and len(prefix["prefix"]) == 4 and all(hm.number(v) and v >= 0 for v in prefix["prefix"]), "Invalid fixed prefix")
        hm.check(not {"future", "future_steps", "final_sha256"}.intersection(prefix), "Prefix exposes future")
        hm.check(outcome["prefix"] == prefix["prefix"], "Continuation changed its visible prefix")
        for optional in ("prefix_steps", "state", "cutoff_sha256"):
            if optional in outcome:
                hm.check(optional in prefix and outcome[optional] == prefix[optional], "Continuation changed cutoff metadata")
        hm.check(outcome["future_steps"] == [r["steps"]*i//100 for i in range(10,101,5)], "Wrong future query steps")
        truth = hm.vector(outcome["future"], "future")
        hm.check((truth >= 0).all(), "Observed NLL must be nonnegative")
        hm.check(outcome["forecast_lock"] == lock_hash, "Outcome references a different forecast lock")
        begin, end = timestamp(outcome["started_utc"]), timestamp(outcome["completed_utc"])
        hm.check(locked < begin <= end and hm.number(outcome["elapsed_s"]) and outcome["elapsed_s"] >= 0,
                 "Outcome predates lock or has invalid duration")
        starts.append(begin); ends.append(end)
        elapsed[str(outcome.get("shard", "unspecified"))] += outcome["elapsed_s"]
        if "elapsed_s" in prefix:
            hm.check(hm.number(prefix["elapsed_s"]) and prefix["elapsed_s"] >= 0, "Invalid prefix elapsed time")
            prefix_elapsed[str(prefix.get("shard", "unspecified"))] += prefix["elapsed_s"]
            prefix_elapsed_records += 1
        if "completed_utc" in prefix:
            hm.check(timestamp(prefix["completed_utc"]) < locked, "Prefix completed after forecast lock")
            prefix_time_checks += 1
            if "started_utc" in prefix:
                hm.check(timestamp(prefix["started_utc"]) <= timestamp(prefix["completed_utc"]), "Prefix time reversal")
        for suffix, expected in (("cutoff", prefix["cutoff_sha256"]), ("final", outcome["final_sha256"])):
            cp = root/"prefix"/(rid+f".{suffix}.pt")
            hashed(cp, expected)
            checkpoints.add(cp.resolve())
        prefixes[rid] = prefix
        curves.append(truth)
        rows.append({**r, "prefix": prefix["prefix"], "prefix_steps": ps,
                     "future": outcome["future"], "future_steps": outcome["future_steps"]})
    hm.check({p.resolve() for p in (root/"prefix").glob("*.pt")} == checkpoints, "Unbound or missing target checkpoint")
    warmups = defaultdict(list)
    for r in plan:
        warmups[r["cell"], r["recipe"], r["seed"]].append(prefixes[r["run_id"]])
    for pair in warmups.values():
        hm.check(pair[0]["prefix"] == pair[1]["prefix"], "Flat/cosine warmup measurements differ")
        if "state" in pair[0] or "state" in pair[1]:
            hm.check(pair[0].get("state") == pair[1].get("state"), "Flat/cosine cutoff states differ")
    supplied = {}
    for line in (root/"forecasts/predictions.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        p = hm.loads(line)
        hm.check(isinstance(p, dict) and set(p) == {"run_id", "method", "prediction"}
                 and p["run_id"] in ids and p["method"] in methods, "Unknown prediction binding")
        key = p["run_id"], p["method"]
        hm.check(key not in supplied, "Duplicate prediction")
        supplied[key] = hm.vector(p["prediction"], "prediction")
    hm.check(set(supplied) == set(itertools.product(ids, methods)), "Incomplete prediction coverage")
    truth = np.array(curves)
    predictions = {m:np.array([supplied[r["run_id"],m] for r in plan]) for m in methods}
    recipes = sorted({r["recipe"] for r in plan})
    labels = np.array([r["recipe"] for r in plan])
    scopes = {"all": np.arange(len(plan))}
    scopes.update({f"cell:{c}": np.array([i for i,r in enumerate(plan) if r["cell"] == c]) for c in CELLS})
    scopes.update({f"schedule:{s}": np.array([i for i,r in enumerate(plan) if r["schedule"] == s]) for s in ("flat","cosine")})
    scopes.update({f"cell:{c}/schedule:{s}": np.array([i for i,r in enumerate(plan) if r["cell"] == c and r["schedule"] == s])
                   for c in CELLS for s in ("flat","cosine")})
    summary, comparisons = {}, {}
    samples = np.array(list(itertools.product(range(4), repeat=4)))
    for scope, indices in scopes.items():
        summary[scope] = {}
        for method in methods:
            x, y = predictions[method][indices], truth[indices]
            summary[scope][method] = {**hm.score(x,y), "predicted_endpoint_mean": float(x[:,-1].mean()),
                "observed_endpoint_mean": float(y[:,-1].mean()), "predicted_per_query_mean": x.mean(axis=0).tolist(),
                "observed_per_query_mean": y.mean(axis=0).tolist(), "negative_prediction_count": int((x < 0).sum())}
        comparisons[scope] = {f"{candidate}_vs_{reference}": {
            "candidate": candidate, "reference": reference,
            **hm.compare(abs(predictions[reference][indices]-truth[indices]),
                         abs(predictions[candidate][indices]-truth[indices]), labels[indices], recipes, samples)}
            for candidate, reference in COMPARISONS}
    metrics = {"schema_version": 1, "population": {"runs":64, "recipes":recipes, "recipe_groups":4,
               "cells": {c:{"role":CELLS[c], "params":next(r["params"] for r in plan if r["cell"] == c)} for c in CELLS},
               "schedules":["flat","cosine"], "methods":methods, "method_roles":roles, "query_fractions":hm.FRACTIONS,
               "weighting":"Equal recipe, cell, schedule and seed cells; equal logged query points within each window.",
               "units":"Validation natural-log loss", "grouping":"All architecture cells, schedules and seeds sharing a target LR recipe are one group."},
               "descriptive_bootstrap": {"unit":"recipe", "groups":4, "draws":len(samples),
                   "method":"Exact enumeration of all 4^4 with-replacement recipe resamples; percentile interval.",
                   "interpretation":"Descriptive sensitivity for four fixed LR recipes, not a calibrated population confidence guarantee."},
               "methods_by_scope":summary, "comparisons_by_scope":comparisons}
    audit = {"status":"passed", "runs":64, "prediction_rows":len(supplied), "methods":len(methods),
             "locked_utc":lock["locked_utc"], "all_outcomes_started_after_lock":True,
             "prefix_completion_time_checks":prefix_time_checks, "attempt_receipts":attempt_presence,
             "checkpoint_files_hashed_without_loading":len(checkpoints), "warmup_identity_pairs":len(warmups),
             "input_sha256":hashes, "input_bytes_hashed":total_bytes,
             "prefix_elapsed_records":prefix_elapsed_records,
             "prefix_worker_elapsed_seconds":dict(prefix_elapsed),
             "prefix_worker_elapsed_total":sum(prefix_elapsed.values()) if prefix_elapsed_records else None,
             "suffix_worker_elapsed_seconds":dict(elapsed), "suffix_worker_elapsed_total":sum(elapsed.values()),
             "declared_optimizer_steps":{"prefix":sum(r["steps"]//20 for r in plan),
                 "suffix":sum(r["steps"]-r["steps"]//20 for r in plan), "total":sum(r["steps"] for r in plan)},
             "first_suffix_start":min(starts).isoformat(), "last_suffix_end":max(ends).isoformat(),
             "minimum_lock_to_suffix_seconds":min((t-locked).total_seconds() for t in starts),
             "evaluator_sha256":sha(__file__), "metric_helper_sha256":sha(Path(hm.__file__)),
             "elapsed_audit_seconds":time.perf_counter()-started,
             "limitations":["Hashes and timestamps establish saved-artifact consistency, not independent observation of GPU execution.",
                "Model/source fitting and donor provenance are outside this audit; source-file bindings are audited separately.",
                "Checkpoints are not loaded. Parameter counts are plan/receipt declarations, not independently counted tensors.",
                "No incomplete or failed target is silently excluded. Prefix completion timing is checked only where supplied."]}
    for row in rows:
        row["predictions"] = {m:supplied[row["run_id"],m].tolist() for m in methods}
    return {"metrics":metrics, "audit":audit, "rows":rows}


HTML = r'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'"><title>Architecture transfer · forecast results</title><style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f5;color:#172c36;font:14px/1.55 system-ui,-apple-system,sans-serif}main{max-width:1220px;margin:auto;padding:34px 24px}h1{font-size:clamp(30px,5vw,48px);line-height:1.12;letter-spacing:-.04em;margin:8px 0 14px}h2{font-size:20px;margin:0}p{margin:8px 0}.eyebrow{font-size:11px;font-weight:750;letter-spacing:.12em;color:#14776b;text-transform:uppercase}.muted,.note{color:#61727c}.note{font-size:12px}.notice{border-left:3px solid #b89052;background:#fffaf0;color:#745831;padding:12px 16px;margin:20px 0}.panel,.stat{border:1px solid #dce4e3;border-radius:13px;background:white}.panel{padding:22px;margin:20px 0}.stats,.controls{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:18px 0}.stat{padding:14px 18px}.stat strong{display:block;font-size:26px}.stat span{font-size:12px;color:#61727c}.controls label{display:flex;flex-direction:column;gap:5px;color:#61727c;font-size:12px}select{width:100%;min-width:0}.controls label,.run label{min-width:0}select,button{font:inherit;color:inherit;border:1px solid #dce4e3;background:white;border-radius:8px;padding:8px;min-height:38px;max-width:100%}button{cursor:pointer}button:hover{border-color:#6c52cc}select:focus-visible,button:focus-visible,summary:focus-visible{outline:3px solid #b7a7eb;outline-offset:2px}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{padding:10px;text-align:right;border-bottom:1px solid #edf0f0;white-space:nowrap}th{font-size:10px;text-transform:uppercase;letter-spacing:.03em;color:#61727c}td{font-size:12px}th:first-child,td:first-child{text-align:left}td.role{white-space:normal;min-width:180px;max-width:290px;font-size:11px;color:#61727c}.active{background:#f2eefc}.method{border:0;padding:0;background:transparent;min-height:25px;text-align:left}.comparisons{display:grid;grid-template-columns:1fr 1fr;gap:12px}.comparison{background:#f7f8fa;border-radius:9px;padding:14px}.comparison strong{font-size:22px;display:block}.positive{color:#14776b}.negative{color:#9b4f43}.run{display:grid;grid-template-columns:3fr 1fr;gap:14px;margin:16px 0}.run label{display:flex;flex-direction:column;gap:5px;font-size:12px;color:#61727c}.prefix{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:15px 0}.prefix div{background:#f7f5fc;padding:10px 14px;border-radius:8px}.prefix span{font-size:11px;color:#61727c}.prefix strong{display:block}.meta{font:11px/1.6 ui-monospace,monospace;overflow-wrap:anywhere;color:#61727c}svg{width:100%;height:auto;display:block}svg text{font-family:inherit;font-size:11px;fill:#61727c}.legend{display:flex;gap:17px;flex-wrap:wrap;font-size:12px;color:#61727c}.swatch{display:inline-block;width:22px;border-top:3px solid;vertical-align:middle;margin-right:6px}.dashed{border-top-style:dashed}details{margin-top:18px;border-top:1px solid #dce4e3;padding-top:14px}summary{cursor:pointer;font-size:12px;font-weight:650}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:11px/1.7 ui-monospace,monospace;max-height:280px;overflow:auto}.heading{display:flex;justify-content:space-between;gap:15px;align-items:start}.pill{font-size:11px;background:#e8f3ee;color:#21694f;padding:5px 9px;border-radius:20px;white-space:nowrap}@media(max-width:740px){.controls{grid-template-columns:1fr 1fr}.panel{padding:16px}.heading{display:block}.pill{display:inline-block;margin-top:8px}.comparisons{grid-template-columns:1fr}}@media(max-width:480px){main{padding:22px 12px}.stats{grid-template-columns:1fr 1fr;gap:8px}.prefix{grid-template-columns:1fr 1fr;gap:7px}.run{grid-template-columns:1fr}.stat{padding:12px}.panel{padding:13px}}
</style></head><body><main><div class="eyebrow">Training dynamics · architecture transfer</div><h1>Across size and architecture.</h1><p class="muted">A fixed 5% observation, followed by nineteen saved forecasts. Inspect the control, size shift, architecture shift and their combination.</p><div class="notice"><strong>Exploratory evidence.</strong> Sixty-four runs represent four target LR recipe groups. Repeated seeds and architecture cells do not create additional independent recipes. This small-model, single-dataset test cannot establish universal forecasting accuracy.</div><div class="stats"><div class="stat"><strong>64</strong><span>completed target runs</span></div><div class="stat"><strong>4</strong><span>target LR recipe groups</span></div><div class="stat"><strong>4</strong><span>size / architecture cells</span></div><div class="stat"><strong id="methodCount"></strong><span>locked forecast methods</span></div></div>
<section class="panel"><div class="heading"><div><h2>Measured forecasting accuracy</h2><p class="note">Lower MAE is better. Positive paired gain means the candidate reduces error. All losses use natural logs.</p></div><span class="pill">Complete grid · hashes checked</span></div><div class="controls"><label>Architecture cell<select id="cell"></select></label><label>Schedule<select id="schedule"></select></label><label>Selected method<select id="method"></select></label><label>Relative PPL tolerance<select id="tol"><option value="0.01">1%</option><option value="0.02">2%</option><option value="0.05" selected>5%</option></select></label></div><div class="scroll"><table><thead><tr><th>Cell / role</th><th>Runs</th><th>Predicted endpoint</th><th>Actual endpoint</th><th>Endpoint MAE</th><th>All-query MAE</th><th>PPL endpoint</th><th>PPL all 19</th></tr></thead><tbody id="cells"></tbody></table></div><p class="note">Endpoint columns show mean predicted and mean observed loss; their difference is not MAE. PPL hits use |exp(prediction − observation) − 1| ≤ tolerance. “All 19” requires every logged future point to pass for a run.</p><div id="comparisons" class="comparisons"></div><p class="note">The two comparisons were chosen before scoring. Intervals enumerate all 256 recipe-bootstrap resamples of four fixed recipes; they are descriptive, not a population accuracy guarantee.</p><details open><summary>All methods in the selected population</summary><div class="scroll"><table><thead><tr><th>Method</th><th>Recorded role</th><th>10% MAE</th><th>25–100% MAE</th><th>All-query MAE</th><th>Endpoint MAE</th><th>PPL endpoint</th><th>PPL all 19</th></tr></thead><tbody id="methods"></tbody></table></div></details></section>
<section class="panel"><h2>A saved forecast and its outcome</h2><p class="note">Run choices follow cell, recipe, schedule and seed order. The initial example is selected without inspecting forecast error.</p><div class="run"><label>Run within the selected population<select id="run"></select></label><label>Comparator<select id="reference"></select></label></div><div class="meta" id="runMeta"></div><div class="prefix" id="prefix"></div><svg id="chart" role="img" aria-label="Selected forecast, comparator and actual future loss" viewBox="0 0 1000 360"></svg><div class="legend" id="legend"></div><details><summary>Exact logged queries</summary><div class="scroll"><table><thead><tr><th>Progress</th><th>Step</th><th>Selected</th><th>Comparator</th><th>Actual</th></tr></thead><tbody id="queries"></tbody></table></div></details><p class="note">The four prefix observations stay fixed. Lines connect logged future points for readability; no forecast is updated here.</p></section>
<section class="panel"><h2>Interpretation and receipts</h2><p class="note">Method roles are preserved from the manifest. Donor-assisted forecasts can use additional training observations, so their gains alone do not establish a compute-matched causal benefit. Declared parameter counts describe the cells; checkpoints were hashed without loading tensors.</p><p class="note">Only complete saved targets are scored. A hash and receipt audit checks consistency and timestamp ordering; model-fitting and donor/source provenance are audited separately. All displayed numbers are embedded in this offline file.</p><details><summary>Audit record and input hashes</summary><pre id="audit"></pre></details></section></main><script id="data" type="application/json">__DATA__</script><script>
'use strict';const D=JSON.parse(document.getElementById('data').textContent),M=D.metrics,P=M.population,$=id=>document.getElementById(id),esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])),f=n=>Number(n).toFixed(4),options=(id,values,label=x=>x)=>{$(id).innerHTML=values.map(v=>`<option value="${esc(v)}">${esc(label(v))}</option>`).join('')};
options('cell',['all',...Object.keys(P.cells)],c=>c==='all'?'All cells':c+' · '+P.cells[c].role);options('schedule',['all',...P.schedules]);options('method',P.methods);options('reference',P.methods);$('method').value='blend';$('reference').value='anchor';$('methodCount').textContent=P.methods.length;$('audit').textContent=JSON.stringify(D.audit,null,2);
function scope(cell=$('cell').value,schedule=$('schedule').value){return [cell==='all'?'':'cell:'+cell,schedule==='all'?'':'schedule:'+schedule].filter(Boolean).join('/')||'all'}
function hits(s){const h=s.relative_perplexity_hits[$('tol').value];return [`${h.endpoint_count}/${s.runs} · ${(100*h.endpoint_fraction).toFixed(1)}%`,`${h.all_count}/${s.runs} · ${(100*h.all_fraction).toFixed(1)}%`]}
function tables(){const name=$('method').value,key=scope();$('cells').innerHTML=Object.keys(P.cells).map(c=>{const s=M.methods_by_scope[scope(c)][name],h=hits(s);return `<tr class="${c===$('cell').value?'active':''}"><td>${esc(c)}<br><span class="note">${esc(P.cells[c].role)} · ${P.cells[c].params.toLocaleString()} parameters</span></td><td>${s.runs}</td><td>${f(s.predicted_endpoint_mean)}</td><td>${f(s.observed_endpoint_mean)}</td><td>${f(s.endpoint_mae)}</td><td>${f(s.trajectory_mae)}</td><td>${h[0]}</td><td>${h[1]}</td></tr>`}).join('');$('methods').innerHTML=P.methods.map(m=>{const s=M.methods_by_scope[key][m],h=hits(s);return `<tr class="${m===name?'active':''}"><td><button class="method" data-method="${esc(m)}">${esc(m)}</button></td><td class="role">${esc(P.method_roles[m])}</td><td>${f(s.first_point_mae)}</td><td>${f(s.from_25pct_mae)}</td><td>${f(s.trajectory_mae)}</td><td>${f(s.endpoint_mae)}</td><td>${h[0]}</td><td>${h[1]}</td></tr>`}).join('');document.querySelectorAll('[data-method]').forEach(e=>e.onclick=()=>{$('method').value=e.dataset.method;tables();plot()});$('comparisons').innerHTML=Object.values(M.comparisons_by_scope[key]).map(c=>`<div class="comparison"><span class="note">${esc(c.candidate)} vs ${esc(c.reference)} · all-query MAE gain</span><strong class="${c.trajectory.improvement>=0?'positive':'negative'}">${c.trajectory.improvement>0?'+':''}${f(c.trajectory.improvement)} nats</strong><span class="note">Descriptive interval [${c.trajectory.descriptive_95_interval.map(f).join(', ')}]<br>Endpoint gain ${f(c.endpoint.improvement)} · recipe wins/ties/losses ${c.trajectory.recipe_wins}/${c.trajectory.recipe_ties}/${c.trajectory.recipe_losses}</span></div>`).join('')}
function runs(){const old=$('run').value,filtered=D.rows.filter(r=>($('cell').value==='all'||r.cell===$('cell').value)&&($('schedule').value==='all'||r.schedule===$('schedule').value)).sort((a,b)=>Object.keys(P.cells).indexOf(a.cell)-Object.keys(P.cells).indexOf(b.cell)||a.recipe.localeCompare(b.recipe)||a.schedule.localeCompare(b.schedule)||a.seed-b.seed);options('run',filtered.map(r=>r.run_id),id=>{const r=filtered.find(r=>r.run_id===id);return `${r.cell} · ${r.recipe} · ${r.schedule} · seed ${r.seed}`});if(filtered.some(r=>r.run_id===old))$('run').value=old;plot()}
function plot(){const r=D.rows.find(r=>r.run_id===$('run').value);if(!r)return;const selected=$('method').value,reference=$('reference').value,series=[{v:r.predictions[reference],color:'#8b9aa4',dash:true},{v:r.predictions[selected],color:'#6951c8'},{v:r.future,color:'#172c36'}],values=series.flatMap(s=>s.v),low=Math.min(...values),high=Math.max(...values),pad=Math.max(.025,(high-low)*.15),w=Math.max(280,$('chart').getBoundingClientRect().width||1000),h=340,x=q=>48+(q-.1)/.9*(w-66),y=v=>h-35-(v-low+pad)/(high-low+2*pad)*(h-55);$('chart').setAttribute('viewBox',`0 0 ${w} ${h}`);let svg='';for(let i=0;i<5;i++){const v=low-pad+(high-low+2*pad)*i/4;svg+=`<line x1="48" y1="${y(v)}" x2="${w-18}" y2="${y(v)}" stroke="#e5ebeb"/><text x="40" y="${y(v)+4}" text-anchor="end">${v.toFixed(2)}</text>`}for(const q of [.1,.25,.5,.75,1])svg+=`<text x="${x(q)}" y="${h-10}" text-anchor="middle">${100*q}%</text>`;for(const s of series){svg+=`<polyline fill="none" stroke="${s.color}" stroke-width="2" ${s.dash?'stroke-dasharray="6 5"':''} points="${s.v.map((v,i)=>x(P.query_fractions[i])+','+y(v)).join(' ')}"/>`;if(s.color==='#172c36')svg+=s.v.map((v,i)=>`<circle cx="${x(P.query_fractions[i])}" cy="${y(v)}" r="2.4" fill="${s.color}"/>`).join('')}$('chart').innerHTML=svg;$('legend').innerHTML=`<span><i class="swatch" style="color:#6951c8"></i>${esc(selected)}</span><span><i class="swatch dashed" style="color:#8b9aa4"></i>${esc(reference)}</span><span><i class="swatch" style="color:#172c36"></i>Actual</span>`;$('prefix').innerHTML=r.prefix.map((v,i)=>`<div><span>Observed step ${r.prefix_steps[i]} (${[0,1,2.5,5][i]}%)</span><strong>${f(v)}</strong></div>`).join('');$('runMeta').textContent=`${r.run_id} · ${r.params.toLocaleString()} parameters · LR ${r.lr.toPrecision(6)} · weight decay ${r.wd} · ${r.steps} steps`;$('queries').innerHTML=P.query_fractions.map((q,i)=>`<tr><td>${Math.round(q*100)}%</td><td>${r.future_steps[i]}</td><td>${f(r.predictions[selected][i])}</td><td>${f(r.predictions[reference][i])}</td><td>${f(r.future[i])}</td></tr>`).join('')}
for(const id of ['cell','schedule'])$(id).onchange=()=>{tables();runs()};$('method').onchange=()=>{tables();plot()};$('tol').onchange=tables;for(const id of ['run','reference'])$(id).onchange=plot;window.addEventListener('resize',plot);tables();runs();
</script></body></html>'''


def write_reports(root, report_dir):
    report_dir = Path(report_dir)
    paths = [report_dir/name for name in ("metrics.json", "audit.json", "replay.html")]
    hm.check(not any(p.exists() for p in paths), "Reports already exist; use a fresh output location")
    result = evaluate(root)
    encoded = json.dumps(result, separators=(",", ":"), allow_nan=False)
    encoded = encoded.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    contents = [json.dumps(result[key], indent=2, sort_keys=True, allow_nan=False)+"\n" for key in ("metrics", "audit")]
    contents.append(HTML.replace("__DATA__", encoded))
    report_dir.mkdir(parents=True, exist_ok=True)
    for path, content in zip(paths, contents):
        with path.open("x", encoding="utf-8") as stream:
            stream.write(content)
    return {"status":"passed", "runs":64, "methods":len(result["metrics"]["population"]["methods"]),
            "outputs":{p.name:{"path":str(p), "sha256":sha(p)} for p in paths}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("report_dir", type=Path)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(write_reports(args.root, args.report_dir), allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError) as exc:
        print(json.dumps({"status":"failed", "error":str(exc)}))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

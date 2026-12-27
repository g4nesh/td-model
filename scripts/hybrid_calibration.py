"""Exploratory retrospective calibration AFTER the main hybrid selection/report.

Usage: .venv/bin/python -m scripts.hybrid_calibration ROOT FRESH_DEST
The fixed two extreme LR groups are completed donors within each architecture
and schedule. Only the four interior LR groups are scored. No model selection,
base-model training, checkpoint loading, or external requests occur here.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import itertools
import json
from pathlib import Path

import numpy as np

from scripts import hybrid_results as shared
from tdmodel.horizon_metrics import check, number

DONOR_INDICES = (0, 5)
EVALUATION_INDICES = (1, 2, 3, 4)
BASE_METHODS = ('hybrid_primary', 'frozen_20', 'pca', 'recipe_1600', 'reference_decay')
SIMPLE_METHODS = ('cal_donor_curve_mean', 'cal_donor_curve_loglr', 'cal_donor_gain_mean', 'cal_donor_gain_loglr')
METHODS = BASE_METHODS + tuple(f'cal_{kind}__{method}' for method in BASE_METHODS for kind in ('mean','loglr')) + SIMPLE_METHODS
VISIBLE = {'run_id', 'architecture', 'lr', 'schedule', 'loss'}


def fit_donors(rows, supplied):
    """Fit only the 24 completed donor records, never interior-rate outcomes."""
    rates = [shared.RATES[i] for i in DONOR_INDICES]
    cells = defaultdict(list)
    for row in rows:
        check(row['lr'] in rates and row['architecture'] in shared.ARCHITECTURES and row['schedule'] in ('flat','cosine'), 'Unexpected donor group')
        shared.vector(row['loss'],21,'donor loss',True)
        cells[row['architecture'],row['schedule'],row['lr']].append(row)
    check(len({r['run_id'] for r in rows}) == len(rows) == 24 and len(cells) == 12
          and all(len(v)==2 and len({r['seed'] for r in v})==2 for v in cells.values()), 'Expected complete 24-run donor grid')
    groups = {}
    for architecture, schedule in itertools.product(shared.ARCHITECTURES,('flat','cosine')):
        anchors = []
        for lr in rates:
            donors = sorted(cells[architecture,schedule,lr],key=lambda r:r['run_id'])
            truth = np.array([r['loss'][5:] for r in donors])
            gains = np.array([np.array(r['loss'][5:])-r['loss'][4] for r in donors])
            residuals = {method:np.mean([np.asarray(r['loss'][5:])-supplied[r['run_id'],method] for r in donors],0).tolist() for method in BASE_METHODS}
            anchors.append({'lr':lr,'run_ids':[r['run_id'] for r in donors], 'curve':truth.mean(0).tolist(),
                            'gain':gains.mean(0).tolist(), 'residual':residuals})
        groups[f'{architecture}/{schedule}'] = anchors
    return {'schema_version':1, 'groups':groups, 'base_methods':list(BASE_METHODS),
            'donor_rates':rates, 'donor_indices':list(DONOR_INDICES), 'derived_prediction_floor':0.,
            'definitions':{'residual':'Donor actual NLL minus its saved unmodified prediction, separately at each query',
                'mean':'Equal average over both extreme rates and both seeds, within architecture/schedule',
                'loglr':'Average the two seeds at each extreme, then interpolate each query linearly in log LR',
                'gain':'Donor future NLL minus its own observed step-320 NLL; add the interpolated gain to target step-320 NLL'}}


def predict_calibration(model, visible, original):
    """Target future values cannot enter this interface; no companion targets."""
    check(isinstance(visible,dict) and set(visible)==VISIBLE,'Unexpected visible fields')
    check(isinstance(original,dict) and set(original)==set(BASE_METHODS),'Wrong original forecast methods')
    shared.vector(visible['loss'],5,'visible prefix',True)
    for name,values in original.items():
        shared.vector(values,16,f'original {name}')
    check(visible['architecture'] in shared.ARCHITECTURES and visible['schedule'] in ('flat','cosine'), 'Unsupported target group')
    check(number(visible['lr']) and visible['lr'] in [shared.RATES[i] for i in EVALUATION_INDICES], 'Only four interior LRs may be predicted')
    low,high = model['groups'][f"{visible['architecture']}/{visible['schedule']}"]
    weight = float(np.log(visible['lr']/low['lr'])/np.log(high['lr']/low['lr']))
    check(0 < weight < 1,'Target not strictly bracketed by donor rates')
    blend = lambda a,b: (1-weight)*np.asarray(a)+weight*np.asarray(b)
    result = {name:np.asarray(values) for name,values in original.items()}
    for method in BASE_METHODS:
        left,right = np.asarray(low['residual'][method]),np.asarray(high['residual'][method])
        result[f'cal_mean__{method}'] = result[method]+(left+right)/2
        result[f'cal_loglr__{method}'] = result[method]+blend(left,right)
    result['cal_donor_curve_mean'] = (np.asarray(low['curve'])+high['curve'])/2
    result['cal_donor_curve_loglr'] = blend(low['curve'],high['curve'])
    result['cal_donor_gain_mean'] = visible['loss'][-1]+(np.asarray(low['gain'])+high['gain'])/2
    result['cal_donor_gain_loglr'] = visible['loss'][-1]+blend(low['gain'],high['gain'])
    for method in METHODS:
        if method not in BASE_METHODS:
            result[method] = np.maximum(model['derived_prediction_floor'],result[method])
        check(result[method].shape==(16,) and np.isfinite(result[method]).all(),'Invalid calibrated forecast')
    return {method:result[method].tolist() for method in METHODS}


def paired(gains):
    x = np.asarray(gains,dtype=float)
    check(x.shape==(4,) and np.isfinite(x).all(),'Expected four held-out rate gains')
    samples = np.array(list(itertools.product(range(4),repeat=4)))
    return {'mean_gain':float(x.mean()),'per_rate_gain':x.tolist(),
            'descriptive_95_interval':np.quantile(x[samples].mean(1),[.025,.975]).tolist(),
            'rate_wins':int((x>0).sum()),'rate_ties':int((x==0).sum()),'rate_losses':int((x<0).sum()),
            'rate_groups':4,'bootstrap_resamples':256}


def _summaries(rows, forecasts):
    scores,comparisons = {},{}
    contrasts = [(f'cal_{kind}__{method}',method) for method in BASE_METHODS for kind in ('mean','loglr')]
    contrasts += [(candidate,method) for candidate in SIMPLE_METHODS for method in BASE_METHODS]
    for scope in shared.SCOPES:
        scores[scope] = {}
        for method in METHODS:
            scores[scope][method] = {}
            for schedule in ('all','flat','cosine'):
                group = [r for r in rows if shared.in_scope(r,scope) and (schedule=='all' or r['schedule']==schedule)]
                scores[scope][method][schedule] = shared.score([forecasts[r['run_id'],method] for r in group],[r['loss'][5:] for r in group])
        comparisons[scope] = {}
        for candidate,reference in contrasts:
            by_schedule = {}
            for schedule in ('all','flat','cosine'):
                gains = defaultdict(list)
                for i in EVALUATION_INDICES:
                    group = [r for r in rows if r['lr']==shared.RATES[i] and shared.in_scope(r,scope) and (schedule=='all' or r['schedule']==schedule)]
                    truth = [r['loss'][5:] for r in group]
                    a = shared.score([forecasts[r['run_id'],candidate] for r in group],truth)
                    b = shared.score([forecasts[r['run_id'],reference] for r in group],truth)
                    for metric in ('trajectory_mae','late_mae','endpoint_mae'):
                        gains[metric].append(b[metric]-a[metric])
                    for window in ('endpoint','trajectory','late'):
                        gains[window+'_ppl_5pct_fraction'].append(a['relative_perplexity_5pct'][window+'_fraction']-b['relative_perplexity_5pct'][window+'_fraction'])
                by_schedule[schedule] = {key:paired(value) for key,value in gains.items()}
            comparisons[scope][f'{candidate}_vs_{reference}'] = {'candidate':candidate,'reference':reference,'by_schedule':by_schedule}
    return scores,comparisons


def evaluate(root):
    root = Path(root)
    plan,bindings,supplied,hashes = shared.load_contract(root)
    check(set(BASE_METHODS)<=set(plan['methods']),'Missing required unmodified forecasts')
    donor_rates = {shared.RATES[i] for i in DONOR_INDICES}
    donor_bindings = [r for r in bindings if r['lr'] in donor_rates]
    evaluation_bindings = [r for r in bindings if r['lr'] not in donor_rates]
    check(not {r['seed'] for r in donor_bindings}&{r['seed'] for r in evaluation_bindings},'Donor/evaluation seed overlap')
    check({p.stem for p in (root/'targets').glob('*.json')}=={r['run_id'] for r in bindings},'Incomplete or extra target files')
    donors,donor_hashes = shared.read_targets(root,donor_bindings)
    model = fit_donors(donors,supplied)  # Fitting completes before reading any interior outcome file.
    rows,evaluation_hashes = shared.read_targets(root,evaluation_bindings)
    forecasts,records = {},[]
    for row in rows:
        visible = {key:(row[key][:5] if key=='loss' else row[key]) for key in VISIBLE}
        original = {method:supplied[row['run_id'],method].tolist() for method in BASE_METHODS}
        issued = predict_calibration(model,visible,original)
        for method,prediction in issued.items():
            forecasts[row['run_id'],method] = prediction
            records.append({'run_id':row['run_id'],'architecture':row['architecture'],'lr':row['lr'],
                            'schedule':row['schedule'],'seed':row['seed'],'cutoff':320,'method':method,'prediction':prediction})
    scores,comparisons = _summaries(rows,forecasts)
    elapsed = [r.get('elapsed_s') for r in donors]
    known_elapsed = [v for v in elapsed if number(v) and v>=0]
    summary = {'schema_version':1,'status':'Exploratory retrospective architecture-specific calibration, after the main study',
        'population':{'original_runs':72,'donor_runs':24,'evaluation_runs':48,'donor_rate_indices':list(DONOR_INDICES),
            'evaluation_rate_indices':list(EVALUATION_INDICES),'donor_rates':sorted(donor_rates),
            'evaluation_rates':[shared.RATES[i] for i in EVALUATION_INDICES],'architectures':list(shared.ARCHITECTURES),
            'cutoff':320,'horizon':1600,'query_steps':shared.STEPS.tolist(),'methods':list(METHODS),
            'unseen_scope_definition':'LSTM/TCN were unseen by original GRU fitting; they now supply completed same-architecture donors, so this is few-shot adaptation'},
        'donor_cost':{'completed_runs':24,'completed_runs_per_architecture':8,'completed_runs_per_architecture_schedule':4,
            'steps_per_donor':1600,'total_completed_donor_steps':38400,'donor_steps_beyond_original_320_prefixes':30720,
            'completed_validation_queries':504,'new_training_performed_here':False,'outcomes_reused_from_completed_main_study':True,
            'sum_run_elapsed_seconds':float(sum(known_elapsed)) if len(known_elapsed)==24 else None,
            'runs_with_elapsed_seconds':len(known_elapsed),'elapsed_definition':'Sum of recorded run durations, not exclusive GPU-seconds, elapsed wall time, or billed cost',
            'original_history_cost_included':False},
        'parameters':model,'methods_by_scope':scores,'paired_comparisons_by_scope':comparisons,
        'definitions':{'gain':'Reference minus calibrated MAE; calibrated minus reference hit fraction, equally weighted by the four interior LR groups',
            'ppl':'abs(exp(predicted NLL-observed NLL)-1)<=.05; whole-trajectory hits require all16 points',
            'late':'Strictly after step800, ten query points880..1600',
            'negative_predictions':'Derived forecasts floored at zero; unmodified archived forecasts preserved exactly'},
        'provenance':{**hashes,'donor_target_sha256':donor_hashes,'evaluation_target_sha256':evaluation_hashes,
            'script_sha256':shared.digest(Path(__file__).read_bytes()),'metric_helper_sha256':shared.digest(Path(shared.__file__).read_bytes()),
            'main_study_ordering_verified':False,'base_model_refitting_performed':False,'calibration_parameters_fitted_on_interior_outcomes':False},
        'limitations':['Run only after the original selection and reporting. The caller enforces ordering; this tool does not validate that earlier stage.',
            'Donor rate groups are fixed at indices0 and5. No donor is scored and no calibration method is selected using the four interior outcomes.',
            'All outcomes may already have been examined in the main study; this is exploratory, not a fresh prospective or zero-shot result.',
            'Four fixed evaluation rates and dependent schedule/architecture/seed measurements support descriptive intervals only; no multiplicity correction.',
            'All comparisons condition on the same fitted donors. Four-rate bootstrap intervals do not include uncertainty from collecting different donor seeds.',
            'Completed architecture-specific donors have a cost. These results alone do not establish net training-compute savings.']}
    return summary,records


def run(root,dest):
    dest = Path(dest)
    check(not dest.exists(),'Use a fresh calibration destination')
    summary,records = evaluate(root)
    prediction_bytes = ''.join(json.dumps(r,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n' for r in records).encode()
    summary['provenance']['calibration_predictions_sha256'] = shared.digest(prediction_bytes)
    summary['created_utc'] = datetime.now(timezone.utc).isoformat()
    summary_bytes = (json.dumps(summary,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    dest.mkdir(parents=True)
    for filename,content in (('calibration-predictions.jsonl',prediction_bytes),('calibration.json',summary_bytes)):
        with (dest/filename).open('xb') as stream:
            stream.write(content)
    return {'status':'exploratory_calibration_reported','donor_runs':24,'evaluation_runs':48,'methods':len(METHODS),
            'outputs':{name:str(dest/name) for name in ('calibration.json','calibration-predictions.jsonl')}}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path);parser.add_argument('dest',type=Path)
    args=parser.parse_args(argv)
    try:
        print(json.dumps(run(args.root,args.dest),allow_nan=False));return 0
    except (OSError,ValueError,KeyError,TypeError,ArithmeticError) as exc:
        print(json.dumps({'status':'failed','error':str(exc)}));return 1


if __name__=='__main__':
    raise SystemExit(main())

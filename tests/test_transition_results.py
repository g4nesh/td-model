"""Synthetic shared-grid, timing and paired-seed checks; no training."""
import copy
import csv
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np
from scripts.transition_results import CUTOFFS, METHODS, evaluate, ranking, timing, write_results


class TransitionResultsTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)/'input';(self.root/'targets').mkdir(parents=True)
        self.predictions=[]
        for rate in range(6):
            for schedule in ('flat','cosine'):
                for seed in range(4):
                    rid=f'r{rate}-{schedule}-{seed}'
                    truth=[3.+rate*.01+seed*.001-.01*i-.4*(i>=2) for i in range(16)]
                    row={'run_id':rid,'cell':'gru_large','lr':.0003+rate*.0002,'schedule':schedule,'seed':seed,
                         'loss':[5.,4.6,4.2,3.8,3.6]+truth,'other_metadata':{'kept':True}}
                    (self.root/'targets'/(rid+'.json')).write_text(json.dumps(row))
                    for cutoff in CUTOFFS:
                        for method in METHODS:
                            offset=.005 if method=='timing_full' or (method=='timing_loss' and cutoff==160) else .01
                            pred=[v+offset for v in truth]
                            if method=='recipe_mean':pred=[v-seed*.001+.0015+.1 for v in truth]
                            if method=='timing_loss' and cutoff==40:
                                pred=[3.+rate*.01+seed*.001-.01*i-.4*(i>=3)+.01 for i in range(16)]
                            self.predictions.append({'run_id':rid,'cutoff':cutoff,'method':method,'prediction':pred})
        self.save()

    def save(self):
        (self.root/'predictions.jsonl').write_text('\n'.join(json.dumps(p) for p in self.predictions))

    def test_common_grid_metrics_and_exact_recipe_contrasts(self):
        m,scores,rows=evaluate(self.root)
        self.assertEqual(m['population']['scored_steps'],list(range(200,801,40)))
        self.assertEqual(len(scores),48*3*7)
        self.assertEqual(len(rows),48)
        self.assertEqual(m['uncertainty']['resamples'],46656)
        a=m['scores']['120']['timing_loss']['all'];b=m['scores']['40']['timing_loss']['all']
        self.assertAlmostEqual(a['trajectory_mae'],.01)
        self.assertAlmostEqual(b['trajectory_mae'],.035)
        self.assertEqual(a['timing']['mae_steps'],0)
        self.assertEqual(b['timing']['mae_steps'],40)
        self.assertEqual(a['timing']['actual_mean_step'],280)
        self.assertEqual(b['timing']['predicted_mean_step'],320)
        self.assertEqual(a['relative_perplexity_5pct']['trajectory_count'],48)
        self.assertEqual(b['relative_perplexity_5pct']['trajectory_count'],0)
        self.assertEqual(b['relative_perplexity_5pct']['endpoint_count'],48)
        self.assertEqual(a['seed_discrimination']['at_280']['eligible'],72)
        self.assertEqual(a['seed_discrimination']['all_queries']['eligible'],72*16)
        self.assertEqual(a['seed_discrimination']['at_280']['accuracy'],1.)
        baseline=m['scores']['120']['recipe_mean']['all']
        self.assertEqual(baseline['seed_discrimination']['at_280']['accuracy'],.5)
        comparison=m['comparisons']['120:timing_loss_vs_120:recipe_mean']['by_scope']['all']
        self.assertAlmostEqual(comparison['trajectory_mae']['mean_gain'],.09)
        self.assertTrue(np.allclose(comparison['trajectory_mae']['descriptive_95_interval'],[.09,.09]))
        self.assertAlmostEqual(comparison['seed_at_280_accuracy']['mean_gain'],.5)
        self.assertAlmostEqual(m['comparisons']['120:timing_loss_vs_40:timing_loss']['by_scope']['all']['trajectory_mae']['mean_gain'],.025)

    def test_seed_tie_fairness_and_timing_window(self):
        rows=[{'lr':.001,'schedule':'flat','seed':i} for i in range(4)]
        actual=np.array([[1.+v]*16 for v in (0,0,1,2)])
        tied=ranking(np.zeros_like(actual),actual,rows)
        self.assertEqual(tied['at_280']['eligible'],5)
        self.assertEqual(tied['at_280']['actual_ties_excluded'],1)
        self.assertEqual(tied['at_280']['prediction_ties_half_credit'],5)
        self.assertEqual(tied['at_280']['accuracy'],.5)
        self.assertEqual(ranking(actual,actual,rows)['all_queries']['accuracy'],1)
        self.assertEqual(ranking(-actual,actual,rows)['all_queries']['accuracy'],0)
        # Flat curves choose earliest ending step, with all 15 intervals tied.
        step,drop,ties=timing(np.ones((1,16)))
        self.assertEqual(step.tolist(),[240]);self.assertEqual(drop.tolist(),[0]);self.assertEqual(ties.tolist(),[15])
        all_tied=ranking(actual[:2],actual[:2],rows[:2])
        self.assertIsNone(all_tied['at_280']['accuracy'])

    def test_incomplete_duplicate_and_bad_query_shapes(self):
        self.predictions.append(copy.deepcopy(self.predictions[0]));self.save()
        with self.assertRaisesRegex(ValueError,'Duplicate prediction'):evaluate(self.root)
        self.predictions=self.predictions[:-2];self.save()
        with self.assertRaisesRegex(ValueError,'Incomplete'):evaluate(self.root)
        self.predictions[0]['prediction']=[1.]*15;self.save()
        with self.assertRaisesRegex(ValueError,'16 finite'):evaluate(self.root)

    def test_missing_targets_and_no_partial_outputs(self):
        next((self.root/'targets').glob('*.json')).unlink()
        dest=Path(self.temp.name)/'reports'
        with self.assertRaisesRegex(ValueError,'48 target'):write_results(self.root,dest)
        self.assertFalse(dest.exists())

    def test_reports_and_offline_javascript(self):
        dest=Path(self.temp.name)/'reports';result=write_results(self.root,dest)
        self.assertEqual(set(result['outputs']),{'metrics.json','scores.csv','replay.html'})
        with (dest/'scores.csv').open() as stream:
            rows=list(csv.DictReader(stream))
        self.assertEqual(len(rows),1008)
        self.assertIn('actual_drop_step',rows[0]);self.assertIn('predicted_drop_step',rows[0])
        with self.assertRaisesRegex(ValueError,'already exists'):write_results(self.root,dest)
        if shutil.which('node'):
            html=(dest/'replay.html').read_text();js=html.split('<script>')[1].split('</script>')[0]
            payload=json.loads(html.split('<script id="data" type="application/json">')[1].split('</script>')[0])
            path=Path(self.temp.name)/'qa.js';path.write_text(js)
            subprocess.run(['node','--check',str(path)],check=True,capture_output=True)
            stub='''const elements={};function el(id){if(!elements[id]){const e={value:'',textContent:'',getBoundingClientRect:()=>({width:340}),setAttribute:()=>{}};let html='';Object.defineProperty(e,'innerHTML',{get:()=>html,set:v=>{html=v;if(v.startsWith('<option'))e.value=v.match(/value="([^"]*)"/)[1]}});elements[id]=e}return elements[id]};global.document={getElementById:el,querySelectorAll:()=>[]};global.window={addEventListener:()=>{}};\n'''
            stub+="el('data').textContent="+json.dumps(json.dumps(payload))+";\n"
            checks="\nif(!el('scores').innerHTML.includes('timing_loss'))throw Error('missing scores');el('cutoff').value='160';el('cutoff').onchange();el('schedule').value='flat';el('schedule').onchange();el('method').value='timing_full';el('method').onchange();if(el('queries').innerHTML.includes('undefined')||el('chart').innerHTML.includes('NaN'))throw Error('broken replay');"
            path.write_text(stub+js+checks);subprocess.run(['node',str(path)],check=True,capture_output=True)


if __name__=='__main__':unittest.main()

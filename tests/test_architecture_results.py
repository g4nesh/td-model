"""Synthetic complete-grid checks for architecture-transfer result integrity."""
import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from scripts.architecture_results import CELLS, evaluate, sha, validate_plan, write_reports


class ArchitectureResultsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)/'input'
        for name in ('forecasts', 'prefix', 'outcomes'):
            (self.root/name).mkdir(parents=True)
        self.plan, self.predictions = [], []
        self.methods = ['anchor', 'blend', 'donor_curve']
        self.manifest = dict(methods=self.methods, roles={m:m+' role' for m in self.methods}, prefix_sha256={})
        special = True
        for ci, cell in enumerate(CELLS):
            for recipe in range(4):
                for schedule in ('flat', 'cosine'):
                    for rep in range(2):
                        rid = f'{cell}-r{recipe}-{schedule}-{rep}'
                        row = dict(run_id=rid, cell=cell, recipe=f'r{recipe}', steps=800, lr=.0004+.0002*recipe,
                                   wd=.075, schedule=schedule, seed=recipe*2+rep, params=1000+ci*200,
                                   architecture={'layers':2, 'family':'gru' if cell.startswith('gru') else 'transformer'})
                        self.plan.append(row)
                        for suffix in ('cutoff', 'final'):
                            (self.root/'prefix'/(rid+'.'+suffix+'.pt')).write_bytes((rid+suffix).encode())
                        prefix = dict(row, status='completed', prefix=[5.+rep*.01,4.5,4.,3.5],
                                      prefix_steps=[0,8,20,40], cutoff_sha256=sha(self.root/'prefix'/(rid+'.cutoff.pt')),
                                      started_utc='2026-12-26T00:00:00+00:00', completed_utc='2026-12-26T00:01:00+00:00')
                        self.write(self.root/'prefix'/(rid+'.json'), prefix)
                        self.manifest['prefix_sha256'][rid] = sha(self.root/'prefix'/(rid+'.json'))
                        truth = [3.-i*.02+rep*.001 for i in range(19)]
                        outcome = dict(row, status='completed', prefix=prefix['prefix'], prefix_steps=prefix['prefix_steps'],
                                       future=truth, future_steps=list(range(80,801,40)),
                                       final_sha256=sha(self.root/'prefix'/(rid+'.final.pt')),
                                       started_utc='2026-12-26T00:20:00+00:00', completed_utc='2026-12-26T00:21:00+00:00', elapsed_s=60.)
                        self.write(self.root/'outcomes'/(rid+'.json'), outcome)
                        for method, offset in [('anchor',.1),('blend',.01),('donor_curve',.005)]:
                            prediction = [v+offset for v in truth]
                            if special and method == 'blend':
                                prediction[0] = truth[0]+.03
                            self.predictions.append(dict(run_id=rid, method=method, prediction=prediction))
                        special = False
        self.write(self.root/'plan.json', self.plan)
        self.manifest['plan_sha256'] = sha(self.root/'plan.json')
        self.write(self.root/'forecasts/parameters.json', {'fixture':True})
        self.seal()

    @staticmethod
    def write(path, value):
        path.write_text(json.dumps(value, allow_nan=False))

    def seal(self):
        self.write(self.root/'forecasts/manifest.json', self.manifest)
        (self.root/'forecasts/predictions.jsonl').write_text('\n'.join(json.dumps(r) for r in self.predictions))
        self.write(self.root/'forecasts/lock.json', {**{name:sha(self.root/'forecasts'/name)
                   for name in ('manifest.json','parameters.json','predictions.jsonl')},
                   'locked_utc':'2026-12-26T00:10:00+00:00'})
        lock = sha(self.root/'forecasts/lock.json')
        for p in (self.root/'outcomes').glob('*.json'):
            self.write(p, dict(json.loads(p.read_text()), forecast_lock=lock))

    def test_metrics_grouping_and_literal_hits(self):
        result = evaluate(self.root)
        m, a = result['metrics'], result['audit']
        s = m['methods_by_scope']['all']['blend']
        self.assertAlmostEqual(s['trajectory_mae'], .01+.02/(64*19))
        self.assertAlmostEqual(s['endpoint_mae'], .01)
        self.assertAlmostEqual(s['predicted_endpoint_mean']-s['observed_endpoint_mean'], .01)
        self.assertEqual(s['relative_perplexity_hits']['0.02']['endpoint_count'],64)
        self.assertEqual(s['relative_perplexity_hits']['0.02']['all_count'],63)
        self.assertEqual(s['relative_perplexity_hits']['0.01']['endpoint_count'],0)
        self.assertEqual(m['methods_by_scope']['all']['donor_curve']['relative_perplexity_hits']['0.01']['all_count'],64)
        self.assertEqual(m['population']['recipe_groups'],4)
        self.assertEqual(m['descriptive_bootstrap']['draws'],256)
        self.assertEqual(len(m['methods_by_scope']),15)
        comparison=m['comparisons_by_scope']['all']['blend_vs_anchor']['trajectory']
        self.assertAlmostEqual(comparison['improvement'], .09-.02/(64*19))
        self.assertEqual(comparison['recipe_wins'],4)
        self.assertEqual(len(comparison['per_recipe_improvement']),4)
        self.assertEqual(a['checkpoint_files_hashed_without_loading'],128)
        self.assertEqual(a['warmup_identity_pairs'],32)
        self.assertEqual(a['suffix_worker_elapsed_total'],3840.)
        self.assertNotIn('torch',sys.modules)

    def test_grid_and_missing_outcomes_fail_without_output(self):
        with self.assertRaisesRegex(ValueError,'64-run'):
            validate_plan(self.plan[:-1])
        bad=copy.deepcopy(self.plan)
        bad[0]['recipe']='new-recipe'
        with self.assertRaises(ValueError):
            validate_plan(bad)
        next((self.root/'outcomes').glob('*.json')).unlink()
        out=Path(self.temp.name)/'report'
        with self.assertRaisesRegex(ValueError,'Incomplete'):
            write_reports(self.root,out)
        self.assertFalse(out.exists())

    def test_duplicate_and_missing_predictions_rejected(self):
        self.predictions.append(copy.deepcopy(self.predictions[0]));self.seal()
        with self.assertRaisesRegex(ValueError,'Duplicate prediction'):
            evaluate(self.root)
        self.predictions=self.predictions[1:-1];self.seal()
        with self.assertRaisesRegex(ValueError,'Incomplete prediction'):
            evaluate(self.root)

    def test_checkpoint_hash_and_lock_order(self):
        p=next((self.root/'prefix').glob('*.final.pt'))
        original=p.read_bytes();p.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'SHA256 mismatch'):
            evaluate(self.root)
        p.write_bytes(original)
        p=next((self.root/'outcomes').glob('*.json'))
        row=json.loads(p.read_text());row['started_utc']='2026-12-26T00:09:00+00:00';self.write(p,row)
        with self.assertRaisesRegex(ValueError,'predates lock'):
            evaluate(self.root)

    def test_suffix_query_and_attempt_coverage(self):
        p=next((self.root/'outcomes').glob('*.json'))
        row=json.loads(p.read_text());original=copy.deepcopy(row);row['future_steps'][-1]=799;self.write(p,row)
        with self.assertRaisesRegex(ValueError,'query steps'):
            evaluate(self.root)
        self.write(p,original)
        self.write(self.root/'prefix'/(self.plan[0]['run_id']+'.attempt.json'),{})
        with self.assertRaisesRegex(ValueError,'Incomplete prefix attempt'):
            evaluate(self.root)

    def test_fresh_report_and_offline_script(self):
        # Escaping is essential even for human-readable roles from a bound manifest.
        self.manifest['roles']['blend']='Example </script><script>unsafe()</script>'
        self.seal()
        out=Path(self.temp.name)/'report'
        receipt=write_reports(self.root,out)
        self.assertEqual(set(receipt['outputs']),{'metrics.json','audit.json','replay.html'})
        html=(out/'replay.html').read_text()
        self.assertNotIn('</script><script>unsafe()',html)
        self.assertIn('\\u003c/script',html)
        with self.assertRaisesRegex(ValueError,'already exist'):
            write_reports(self.root,out)
        if shutil.which('node'):
            js=html.split('<script>')[1].split('</script>')[0]
            payload=json.loads(html.split('<script id="data" type="application/json">')[1].split('</script>')[0])
            p=Path(self.temp.name)/'qa.js';p.write_text(js)
            subprocess.run(['node','--check',str(p)],check=True,capture_output=True)
            stub='''const elements={};function el(id){if(!elements[id]){const e={value:'',textContent:'',getBoundingClientRect:()=>({width:340}),setAttribute:()=>{}};let html='';Object.defineProperty(e,'innerHTML',{get:()=>html,set:v=>{html=v;if(v.startsWith('<option'))e.value=v.match(/value="([^"]*)"/)[1]}});elements[id]=e}return elements[id]};global.document={getElementById:el,querySelectorAll:()=>[]};global.window={addEventListener:()=>{}};el('tol').value='0.05';\n'''
            stub+="el('data').textContent="+json.dumps(json.dumps(payload))+";\n"
            assertions="\nif(!el('cells').innerHTML.includes('64')&&!el('cells').innerHTML.includes('16'))throw Error('table empty');el('cell').value='gru_large';el('cell').onchange();el('schedule').value='flat';el('schedule').onchange();el('method').value='donor_curve';el('method').onchange();if(el('queries').innerHTML.includes('undefined'))throw Error('query failed');if(el('chart').innerHTML.includes('NaN'))throw Error('chart failed');"
            p.write_text(stub+js+assertions)
            subprocess.run(['node',str(p)],check=True,capture_output=True)


if __name__=='__main__':
    unittest.main()

"""Complete synthetic grids exercise receipts, values and offline JavaScript."""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from scripts.render_horizon_pilot import build_payload, render, sha


class HorizonExplorerTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for name in ('prefix', 'outcomes', 'forecasts'):
            (self.root/name).mkdir()
        self.plan = []
        self.methods = ['anchor', 'lookup', 'time_interp', 'law_schedule_power']
        hashes, predictions = {}, []
        for recipe in range(10):
            for steps, schedule in [(400, 'cosine'), (800, 'cosine'), (800, 'flat'), (800, 'linear')]:
                for seed in range(2):
                    r = dict(run_id=f'r{recipe:02d}-{steps}-{schedule}-{seed}', recipe=f'r{recipe:02d}',
                             lr=.0001*(recipe+1), wd=.05, steps=steps, schedule=schedule,
                             seed=seed, cohort=f'{steps}-{schedule}')
                    self.plan.append(r)
                    prefix = dict(r, status='completed', prefix=[4., 3.8, 3.6, 3.4],
                                  prefix_steps=[0, steps//100, steps//40, steps//20])
                    path = self.root/'prefix'/(r['run_id']+'.json')
                    self.write(path, prefix)
                    hashes[r['run_id']] = sha(path)
                    future = [3.3-.02*i+.001*seed for i in range(19)]
                    self.write(self.root/'outcomes'/(r['run_id']+'.json'),
                               dict(prefix, future=future, future_steps=[steps*i//100 for i in range(10, 101, 5)]))
                    for method in self.methods:
                        predictions.append(dict(run_id=r['run_id'], method=method,
                                                prediction=[v+(.01 if method == 'law_schedule_power' else .1) for v in future]))
        self.write(self.root/'plan.json', self.plan)
        self.write(self.root/'forecasts/manifest.json', dict(methods=self.methods,
                   plan_sha256=sha(self.root/'plan.json'), prefix_sha256=hashes,
                   primary_law='law_schedule_power', historical_sha256={}, calibration_sha256={}))
        self.write(self.root/'forecasts/parameters.json', {})
        (self.root/'forecasts/predictions.jsonl').write_text('\n'.join(json.dumps(r) for r in predictions))
        self.write(self.root/'forecasts/lock.json', {name: sha(self.root/'forecasts'/name)
                   for name in ('manifest.json', 'parameters.json', 'predictions.jsonl')})
        lock = sha(self.root/'forecasts/lock.json')
        for r in self.plan:
            path = self.root/'outcomes'/(r['run_id']+'.json')
            self.write(path, dict(json.loads(path.read_text()), forecast_lock=lock))

    @staticmethod
    def write(path, obj):
        path.write_text(json.dumps(obj))

    def test_complete_metrics_and_fresh_html(self):
        payload = build_payload(self.root)
        self.assertEqual(len(payload['rows']), 80)
        s = payload['summary']['budget:800']['law_schedule_power']
        self.assertEqual(s['runs'], 60)
        self.assertAlmostEqual(s['trajectory_mae'], .01)
        self.assertEqual(s['relative_perplexity_hits']['0.02']['all_count'], 60)
        self.assertEqual(s['relative_perplexity_hits']['0.01']['all_count'], 0)
        out = self.root/'explorer.html'
        result = render(self.root, out)
        self.assertEqual(result['methods'], 4)
        self.assertIn('default-src', out.read_text())
        with self.assertRaisesRegex(ValueError, 'already exists'):
            render(self.root, out)
        if shutil.which('node'):
            js = out.read_text().split('<script>')[1].split('</script>')[0]
            js_path = self.root/'check.js'
            js_path.write_text(js)
            subprocess.run(['node', '--check', str(js_path)], check=True, capture_output=True)
            # Small DOM stub catches initialization, comparison and reveal logic errors.
            bootstrap = '''const elements={};function el(id){return elements[id]||(elements[id]={value:'',innerHTML:'',textContent:'',selectedIndex:0,getBoundingClientRect:()=>({width:820}),setAttribute:()=>{}})};
            global.document={getElementById:el,querySelectorAll:()=>[]};global.window={addEventListener:()=>{}};
            el('tolerance').value='0.02';el('timeline').value='0';
            '''
            # The DOM stub must model option assignment's default selected value.
            bootstrap += '''const plainEl=el;document.getElementById=(id)=>{const e=plainEl(id);if(!e.bound){let html='';Object.defineProperty(e,'innerHTML',{get:()=>html,set:v=>{html=v;if(v.startsWith('<option'))e.value=v.match(/value="([^"]*)"/)[1]}});e.bound=true}return e};\n'''
            bootstrap += "el('data').textContent="+json.dumps(json.dumps(payload))+";\n"
            checks = "\nif(!el('cohorts').innerHTML.includes('800'))throw Error('missing cohort');el('reveal').onclick();if(el('trueEnd').textContent==='Hidden')throw Error('reveal failed');el('scope').value='all';el('scope').onchange();el('window').value='later';el('window').onchange();el('nextRecipe').onclick();"
            js_path.write_text(bootstrap+js+checks)
            subprocess.run(['node', str(js_path)], check=True, capture_output=True)

    def test_changed_prefix_rejected(self):
        p = next((self.root/'prefix').glob('*.json'))
        row = json.loads(p.read_text())
        row['prefix'][0] += .1
        self.write(p, row)
        with self.assertRaisesRegex(ValueError, 'Changed input'):
            build_payload(self.root)

    def test_wrong_lock_and_missing_outcome_rejected(self):
        p = next((self.root/'outcomes').glob('*.json'))
        row = json.loads(p.read_text())
        row['forecast_lock'] = 'not-the-lock'
        self.write(p, row)
        with self.assertRaisesRegex(ValueError, 'different forecast lock'):
            build_payload(self.root)
        p.unlink()
        with self.assertRaises(FileNotFoundError):
            build_payload(self.root)


if __name__ == '__main__':
    unittest.main()

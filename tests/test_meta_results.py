"""Selection isolation, confirmation use and exact grouped inference checks."""
import copy
import csv
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scripts.meta_results import SCREEN_INDICES, select, evaluate, report, uncertainty


class MetaResultsTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)/'input';(self.root/'targets').mkdir(parents=True)
        self.dest=Path(self.temp.name)/'report'
        self.methods=['recipe_mean','frozen_20','z_challenger','a_challenger','last_alignment']
        rates=[.0003+i*.0001 for i in range(12)]
        self.plan={'methods':self.methods,'screen_lrs':[rates[i] for i in SCREEN_INDICES],
                   'confirm_lrs':[r for i,r in enumerate(rates) if i not in SCREEN_INDICES],'targets':[]}
        self.predictions=[];self.confirm_paths=[]
        for i,rate in enumerate(rates):
            screen=i in SCREEN_INDICES
            for schedule in ('flat','cosine'):
                for seed in range(4):
                    rid=f'r{i}-{schedule}-{seed}'
                    meta={'run_id':rid,'lr':rate,'schedule':schedule,'cell':'gru_large','seed':seed}
                    self.plan['targets'].append(meta)
                    truth=[3.+seed*.001-.01*q-.4*(q>=2) for q in range(16)]
                    path=self.root/'targets'/(rid+'.json')
                    path.write_text(json.dumps(dict(meta,loss=[5.,4.6,4.2,3.8,3.6]+truth)))
                    if not screen:self.confirm_paths.append(path)
                    for method in self.methods:
                        offset={'recipe_mean':.1,'frozen_20':.03,'last_alignment':.04,
                                'a_challenger':.01 if screen else .2,'z_challenger':.01 if screen else 0.}[method]
                        self.predictions.append({'run_id':rid,'cutoff':160,'method':method,'prediction':[v+offset for v in truth]})
        self.save()

    def save(self):
        (self.root/'plan.json').write_text(json.dumps(self.plan))
        (self.root/'predictions.jsonl').write_text('\n'.join(json.dumps(p) for p in self.predictions))

    def test_screen_selection_never_opens_confirmation(self):
        real=Path.read_bytes;forbidden=set(self.confirm_paths)
        def guarded(path):
            if path in forbidden:raise AssertionError('confirmation target opened during screening')
            return real(path)
        with patch.object(Path,'read_bytes',guarded):
            receipt=select(self.root,self.dest)
        self.assertEqual(receipt['selected_challenger'],'a_challenger')
        self.assertEqual(receipt['confirmation_targets_opened'],0)
        saved=json.loads((self.dest/'selection.json').read_text())
        self.assertIn('last_alignment',saved['eligible_challengers'])
        self.assertNotIn('frozen_20',saved['eligible_challengers'])
        self.assertEqual(len(saved['screen_target_sha256']),48)
        with self.assertRaisesRegex(ValueError,'already exists'):select(self.root,self.dest)

    def test_confirmation_does_not_reselect_and_primary_uses_twelve_groups(self):
        with self.assertRaisesRegex(ValueError,'--stage select'):evaluate(self.root,self.dest)
        select(self.root,self.dest)
        metrics,rows,visible=evaluate(self.root,self.dest)
        self.assertEqual(metrics['selection']['selected_challenger'],'a_challenger')
        self.assertEqual(len(rows),96*len(self.methods));self.assertEqual(len(visible),96)
        self.assertAlmostEqual(metrics['descriptive_scores']['confirm']['a_challenger']['all']['trajectory_mae'],.2)
        self.assertEqual(metrics['descriptive_scores']['confirm']['z_challenger']['all']['trajectory_mae'],0)
        primary=metrics['prespecified_comparisons']['primary_frozen_vs_recipe_mean']['by_schedule']['all']['trajectory_mae']
        self.assertEqual(primary['identified_groups'],12);self.assertAlmostEqual(primary['mean_gain'],.07)
        self.assertEqual(primary['sign_flip']['assignments'],4096)
        self.assertAlmostEqual(primary['sign_flip']['two_sided_p'],2/4096)
        confirmation=metrics['prespecified_comparisons']['confirmation_selected_vs_frozen']['by_schedule']['all']['trajectory_mae']
        self.assertEqual(confirmation['identified_groups'],6);self.assertAlmostEqual(confirmation['mean_gain'],-.17)
        self.assertEqual(confirmation['sign_flip']['assignments'],64)
        self.assertEqual(confirmation['sign_flip']['candidate_better_p'],1.)
        unselected=[r for r in rows if r['split']=='confirm' and r['method']=='z_challenger']
        self.assertTrue(all(r['analysis_role']=='post_selection_descriptive' for r in unselected))

    def test_receipt_and_screen_changes_rejected_before_confirmation_access(self):
        select(self.root,self.dest)
        path=self.dest/'selection.json';receipt=json.loads(path.read_text());receipt['selected_challenger']='z_challenger'
        path.write_text(json.dumps(receipt))
        real=Path.read_bytes
        def guarded(path):
            if path in self.confirm_paths:raise AssertionError('confirmation opened before receipt verification')
            return real(path)
        with patch.object(Path,'read_bytes',guarded):
            with self.assertRaisesRegex(ValueError,'receipt'):evaluate(self.root,self.dest)

    def test_invalid_split_and_prediction_coverage(self):
        original=self.plan['confirm_lrs'][0]
        self.plan['confirm_lrs'][0]=self.plan['screen_lrs'][0];self.save()
        with self.assertRaisesRegex(ValueError,'overlap'):select(self.root,self.dest)
        self.plan['confirm_lrs'][0]=original;self.predictions.append(copy.deepcopy(self.predictions[0]));self.save()
        with self.assertRaisesRegex(ValueError,'Duplicate prediction'):select(self.root,self.dest)

    def test_exact_sign_flips_and_zero_or_unidentified_gains(self):
        positive=uncertainty([1.]*6)
        self.assertEqual(positive['sign_flip']['candidate_better_tail_count'],1)
        self.assertEqual(positive['sign_flip']['two_sided_tail_count'],2)
        self.assertEqual(positive['sign_flip']['candidate_better_p'],1/64)
        self.assertEqual(positive['bootstrap_draws'],46656)
        zero=uncertainty([0.]*6)
        self.assertEqual(zero['sign_flip']['two_sided_p'],1.)
        self.assertEqual(zero['descriptive_95_interval'],[0.,0.])
        self.assertIsNone(uncertainty([1.,None,1.,1.,1.,1.])['sign_flip'])
        first=uncertainty([float(i) for i in range(12)]);second=uncertainty([float(i) for i in range(12)])
        self.assertEqual(first,second);self.assertEqual(first['bootstrap_draws'],20000)

    def test_report_lf_endings_and_offline_controls(self):
        select(self.root,self.dest);result=report(self.root,self.dest)
        self.assertEqual(result['selected_challenger'],'a_challenger')
        raw=(self.dest/'scores.csv').read_bytes();self.assertNotIn(b'\r',raw)
        with (self.dest/'scores.csv').open(newline='') as stream:self.assertEqual(len(list(csv.DictReader(stream))),480)
        with self.assertRaisesRegex(ValueError,'already exist'):report(self.root,self.dest)
        if shutil.which('node'):
            html=(self.dest/'replay.html').read_text();js=html.split('<script>')[1].split('</script>')[0]
            payload=json.loads(html.split('<script id="data" type="application/json">')[1].split('</script>')[0])
            path=Path(self.temp.name)/'qa.js';path.write_text(js)
            subprocess.run(['node','--check',str(path)],check=True,capture_output=True)
            stub='''const elements={};function el(id){if(!elements[id]){const e={value:'',textContent:'',getBoundingClientRect:()=>({width:340}),setAttribute:()=>{}};let html='';Object.defineProperty(e,'innerHTML',{get:()=>html,set:v=>{html=v;if(v.startsWith('<option'))e.value=v.match(/value="([^"]*)"/)[1]}});elements[id]=e}return elements[id]};global.document={getElementById:el,querySelectorAll:()=>[]};global.window={addEventListener:()=>{}};el('split').value='all';el('schedule').value='all';\n'''
            stub+="el('data').textContent="+json.dumps(json.dumps(payload))+";\n"
            checks="\nif(!el('scores').innerHTML.includes('a_challenger'))throw Error('missing table');el('split').value='confirm';el('split').onchange();el('schedule').value='flat';el('schedule').onchange();el('method').value='z_challenger';el('method').onchange();if(el('chart').innerHTML.includes('NaN')||el('queries').innerHTML.includes('undefined'))throw Error('broken replay');"
            path.write_text(stub+js+checks);subprocess.run(['node',str(path)],check=True,capture_output=True)


if __name__=='__main__':unittest.main()

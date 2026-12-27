"""Synthetic long-horizon grid, immutable GRU selection and paired-score tests."""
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
from scripts.hybrid_results import ARCHITECTURES, RATES, evaluate, paired_interval, report, score, select


class HybridResultsTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)/'input';(self.root/'targets').mkdir(parents=True)
        self.dest=Path(self.temp.name)/'report'
        self.methods=['hybrid_primary','recipe_1600','frozen_20','pca','recipe_800','hybrid_z','hybrid_a']
        self.plan={'methods':self.methods,'targets':[]};self.predictions=[];self.unseen_paths=[]
        for architecture in ARCHITECTURES:
            for i,rate in enumerate(RATES):
                for schedule in ('flat','cosine'):
                    for rep in range(2):
                        rid=f'{architecture}-r{i}-{schedule}-{rep}'
                        meta={'run_id':rid,'architecture':architecture,'cell':architecture,'steps':1600,
                              'lr':rate,'wd':.075,'seed':900+2*i+rep,'schedule':schedule}
                        self.plan['targets'].append(meta)
                        truth=[3.+rep*.001-.015*q for q in range(16)]
                        row=dict(meta,status='completed',loss=[5.,4.6,4.2,3.8,3.6]+truth)
                        path=self.root/'targets'/(rid+'.json');path.write_text(json.dumps(row))
                        if architecture!='gru':self.unseen_paths.append(path)
                        for method in self.methods:
                            offset={'recipe_1600':.1,'frozen_20':.12,'pca':.08,'recipe_800':.2,
                                    'hybrid_primary':{'gru':.03,'lstm':.04,'tcn':.06}[architecture],
                                    'hybrid_a':{'gru':.01,'lstm':.2,'tcn':.25}[architecture],
                                    'hybrid_z':.01 if architecture=='gru' else 0.}[method]
                            self.predictions.append({'run_id':rid,'method':method,'cutoff':320,'prediction':[v+offset for v in truth]})
        self.save()

    def save(self):
        (self.root/'plan.json').write_text(json.dumps(self.plan))
        (self.root/'predictions.jsonl').write_text('\n'.join(json.dumps(p) for p in self.predictions))

    def test_selection_reads_only_gru_and_lexical_ties(self):
        actual_read=Path.read_bytes
        def guard(path):
            if path in self.unseen_paths:raise AssertionError('LSTM/TCN outcome opened during selection')
            return actual_read(path)
        with patch.object(Path,'read_bytes',guard):receipt=select(self.root,self.dest)
        self.assertEqual(receipt['selected_hybrid'],'hybrid_a')
        self.assertEqual(receipt['fixed_primary'],'hybrid_primary')
        self.assertEqual(receipt['lstm_or_tcn_targets_opened'],0)
        saved=json.loads((self.dest/'selection.json').read_text())
        self.assertEqual(saved['eligible_hybrids'],['hybrid_a','hybrid_primary','hybrid_z'])
        self.assertEqual(len(saved['gru_target_sha256']),24)
        with self.assertRaisesRegex(ValueError,'already exists'):select(self.root,self.dest)

    def test_fixed_primary_and_equal_weight_unseen_keep_all_six_rate_groups(self):
        with self.assertRaisesRegex(ValueError,'--stage select'):evaluate(self.root,self.dest)
        select(self.root,self.dest);m,scores,rows=evaluate(self.root,self.dest)
        self.assertEqual(m['selection']['selected_hybrid'],'hybrid_a')
        self.assertEqual(m['selection']['fixed_primary'],'hybrid_primary')
        self.assertEqual(len(scores),72*7);self.assertEqual(len(rows),72)
        self.assertEqual(m['population']['query_steps'],list(range(400,1601,80)))
        self.assertEqual(m['population']['late_query_steps'],list(range(880,1601,80)))
        all_unseen=m['methods_by_scope']['unseen']['hybrid_primary']['all']
        self.assertAlmostEqual(all_unseen['trajectory_mae'],.05)
        self.assertEqual(all_unseen['runs'],48)
        self.assertEqual(all_unseen['relative_perplexity_5pct']['trajectory_count'],24)
        primary=m['primary_comparisons']['recipe_1600']
        self.assertEqual(primary['candidate'],'hybrid_primary')
        self.assertEqual(set(primary['by_scope']),{'gru','lstm','tcn','unseen'})
        gain=primary['by_scope']['unseen']['by_schedule']['all']['trajectory_mae']
        self.assertAlmostEqual(gain['mean_gain'],.05)
        self.assertEqual(gain['recipe_groups'],6);self.assertEqual(gain['rate_wins'],6)
        self.assertEqual(gain['bootstrap_resamples'],46656)
        self.assertTrue(np.allclose(gain['descriptive_95_interval'],[.05,.05]))
        selected=m['exploratory_selected_comparisons']['hybrid_primary']
        self.assertEqual(selected['candidate'],'hybrid_a')
        self.assertNotIn('gru',selected['by_scope'])
        self.assertAlmostEqual(selected['by_scope']['unseen']['by_schedule']['all']['trajectory_mae']['mean_gain'],-.175)
        self.assertEqual(m['methods_by_scope']['unseen']['hybrid_z']['all']['trajectory_mae'],0.)
        self.assertEqual(m['selection']['selected_hybrid'],'hybrid_a')  # Never pick the unseen winner.

    def test_late_window_excludes_step_800_and_uses_literal_ppl(self):
        y=np.ones((1,16));pred=y.copy();pred[0,5]+=1. # Step 800, not in late window.
        s=score(pred,y)
        self.assertAlmostEqual(s['trajectory_mae'],1/16)
        self.assertEqual(s['late_mae'],0.);self.assertEqual(s['endpoint_mae'],0.)
        self.assertEqual(s['relative_perplexity_5pct']['trajectory_count'],0)
        self.assertEqual(s['relative_perplexity_5pct']['late_count'],1)
        pred=y+.05
        self.assertEqual(score(pred,y)['relative_perplexity_5pct']['endpoint_count'],0) # exp(.05)-1 > 5%.
        self.assertEqual(score(y-.05,y)['relative_perplexity_5pct']['endpoint_count'],1)
        self.assertEqual(paired_interval([0.]*6)['rate_ties'],6)

    def test_tampered_selection_rejected_before_unseen_read(self):
        select(self.root,self.dest);path=self.dest/'selection.json'
        r=json.loads(path.read_text());r['selected_hybrid']='hybrid_z';path.write_text(json.dumps(r))
        actual_read=Path.read_bytes
        def guard(path):
            if path in self.unseen_paths:raise AssertionError('Unseen outcome read before receipt verification')
            return actual_read(path)
        with patch.object(Path,'read_bytes',guard):
            with self.assertRaisesRegex(ValueError,'receipt'):evaluate(self.root,self.dest)

    def test_bad_grid_and_prediction_coverage(self):
        self.plan['targets'][0]['seed']+=999;self.save()
        with self.assertRaisesRegex(ValueError,'Matched seeds'):select(self.root,self.dest)
        self.plan['targets'][0]['seed']-=999
        self.predictions.append(copy.deepcopy(self.predictions[0]));self.save()
        with self.assertRaisesRegex(ValueError,'Duplicate prediction'):select(self.root,self.dest)
        self.predictions=self.predictions[:-2];self.save()
        with self.assertRaisesRegex(ValueError,'Incomplete run/method'):select(self.root,self.dest)

    def test_failed_or_missing_target_rejected_without_final_reports(self):
        select(self.root,self.dest)
        p=self.unseen_paths[0];r=json.loads(p.read_text());r['status']='failed';p.write_text(json.dumps(r))
        with self.assertRaisesRegex(ValueError,'Noncompleted'):report(self.root,self.dest)
        self.assertFalse((self.dest/'metrics.json').exists())
        p.unlink()
        with self.assertRaisesRegex(ValueError,'Incomplete'):report(self.root,self.dest)

    def test_reports_lf_and_offline_interaction(self):
        select(self.root,self.dest);receipt=report(self.root,self.dest)
        self.assertEqual(receipt['fixed_primary'],'hybrid_primary')
        self.assertEqual(receipt['selected_hybrid'],'hybrid_a')
        self.assertNotIn(b'\r',(self.dest/'scores.csv').read_bytes())
        with (self.dest/'scores.csv').open(newline='') as stream:self.assertEqual(len(list(csv.DictReader(stream))),504)
        with self.assertRaisesRegex(ValueError,'already exist'):report(self.root,self.dest)
        if shutil.which('node'):
            html=(self.dest/'replay.html').read_text();js=html.split('<script>')[1].split('</script>')[0]
            payload=json.loads(html.split('<script id="data" type="application/json">')[1].split('</script>')[0])
            path=Path(self.temp.name)/'qa.js';path.write_text(js)
            subprocess.run(['node','--check',str(path)],check=True,capture_output=True)
            stub='''const elements={};function el(id){if(!elements[id]){const e={value:'',textContent:'',getBoundingClientRect:()=>({width:340}),setAttribute:()=>{}};let html='';Object.defineProperty(e,'innerHTML',{get:()=>html,set:v=>{html=v;if(v.startsWith('<option'))e.value=v.match(/value="([^"]*)"/)[1]}});elements[id]=e}return elements[id]};global.document={getElementById:el,querySelectorAll:()=>[]};global.window={addEventListener:()=>{}};el('schedule').value='all';\n'''
            stub+="el('data').textContent="+json.dumps(json.dumps(payload))+";\n"
            checks="\nif(!el('primaryCards').innerHTML.includes('hybrid_primary'))throw Error('missing primary');el('scope').value='gru';el('scope').onchange();el('schedule').value='flat';el('schedule').onchange();el('method').value='hybrid_z';el('method').onchange();if(!el('primaryCards').innerHTML.includes('hybrid_primary'))throw Error('primary changed');if(el('chart').innerHTML.includes('NaN')||el('queries').innerHTML.includes('undefined'))throw Error('broken replay');"
            path.write_text(stub+js+checks);subprocess.run(['node',str(path)],check=True,capture_output=True)


if __name__=='__main__':unittest.main()

"""Synthetic frozen-parameter diagnostics; no real outcomes or model fits."""
import copy
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scripts.hybrid_diagnostics import diagnose, digest, ranking, reconstruct, write
from tdmodel import hybrid_fit as fit


def fixture_model():
    def norm(n):return {'mean':[0.]*n,'scale':[1.]*n,'active':[True]*n}
    def ridge(n,intercept):return {'mean':[0.]*n,'coef':np.zeros((n,16)).tolist(),'intercept':[intercept]*16}
    means=[{'lr':rate,'schedule':schedule,'loss':[4.-.1*i for i in range(21)],'state':[0.]*48}
           for rate in fit.RATES for schedule in ('flat','cosine')]
    state=ridge(7,.2);state['coef'][-1]=[.1]*16
    return {'schema_version':1,'methods':list(fit.METHODS),'means':means,'loss_norm':norm(6),'state_norm':norm(48),
            'pca':{'basis':[[1.]+[0.]*47],'score_norm':norm(1)},
            'models':{'loss':ridge(6,.1),'state':state,'anchor':ridge(6,.05)},
            'prefix_gate_scale':[.05]*4,'hyperparameters':dict(fit.HYPER)}


class HybridDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)/'root';self.report=Path(self.temp.name)/'report'
        self.report.mkdir()
        for name in ('targets','locks'):(self.root/name).mkdir(parents=True)
        self.model=fixture_model();self.methods=sorted((*fit.METHODS,*fit.LEGACY))
        rates=(.000373,.000513,.000769,.001093,.001617,.002243)
        plan={'methods':self.methods,'targets':[],'sources':{'tdmodel/hybrid_fit.py':digest(Path(fit.__file__).read_bytes())}}
        for architecture in ('gru','lstm','tcn'):
            for i,rate in enumerate(rates):
                for schedule in ('flat','cosine'):
                    for rep in range(2):
                        plan['targets'].append({'run_id':f'r{i}-{architecture}-{schedule}-{rep}','architecture':architecture,
                            'cell':architecture,'lr':rate,'schedule':schedule,'seed':154000+10*i+rep,'steps':1600,'wd':.075})
        self.write_json(self.root/'plan.json',plan);self.write_json(self.root/'model.json',{'hybrid':self.model})
        plan_sha=self.sha(self.root/'plan.json')
        self.write_json(self.root/'lock.json',{'plan':plan_sha,'model':self.sha(self.root/'model.json'),
            'legacy':'0'*64,'development':{},'locked_utc':'2026-12-28T00:00:00+00:00'})
        lock_sha=self.sha(self.root/'lock.json');predictions=[];target_hashes={};gru_hashes={}
        for metadata in plan['targets']:
            architecture=metadata['architecture'];rep=metadata['seed']%10
            shift={'gru':0.,'lstm':.1,'tcn':.3}[architecture]+rep*.01
            state_value={'gru':0.,'lstm':.1,'tcn':99.}[architecture]+rep*.01
            visible={'architecture':architecture,'lr':metadata['lr'],'schedule':metadata['schedule'],
                     'loss':[4.-.1*i+shift for i in range(5)],'state':[{name:state_value for name in fit.STATE_NAMES} for _ in range(4)]}
            legacy={'frozen_20':[3.5-.1*i for i in range(16)],'pca':[3.45-.08*i for i in range(16)],'recipe_800':[3.5-.1*i for i in range(16)]}
            curves={**fit.predict(self.model,visible,legacy),**legacy};rid=metadata['run_id']
            lock={'run_id':rid,'cutoff':320,'visible':visible,'forecasts':curves,'model_lock':lock_sha,
                  'checkpoint':'1'*64,'issued_utc':'2026-12-28T00:01:00+00:00'}
            lp=self.root/'locks'/(rid+'-320.json');self.write_json(lp,lock)
            truth=[3.5-.1*i+rep*.01+shift*.2 for i in range(16)]
            row={**metadata,'status':'completed','loss':visible['loss']+truth,'state':visible['state'],
                 'model_lock':lock_sha,'seal':{'sha256':self.sha(lp),'resume_utc':'2026-12-28T00:01:01+00:00'}}
            path=self.root/'targets'/(rid+'.json');self.write_json(path,row)
            target_hashes[rid]=self.sha(path)
            if architecture=='gru':gru_hashes[rid]=target_hashes[rid]
            predictions.extend({'run_id':rid,'method':m,'cutoff':320,'prediction':curves[m]} for m in self.methods)
        (self.root/'predictions.jsonl').write_text('\n'.join(json.dumps(r) for r in predictions))
        pred_sha=self.sha(self.root/'predictions.jsonl')
        for name in ('plan.json','lock.json'):(self.report/name).write_bytes((self.root/name).read_bytes())
        self.write_json(self.report/'audit.json',{'status':'passed','target_runs':72,'methods':self.methods,
            'preserved_plan_sha256':plan_sha,'preserved_lock_sha256':lock_sha})
        self.write_json(self.report/'selection.json',{'fixed_primary':'hybrid_primary','selected_hybrid':'hybrid_state',
            'saved_utc':'2026-12-28T00:02:00+00:00','plan_sha256':plan_sha,'predictions_sha256':pred_sha,'gru_target_sha256':gru_hashes})
        self.write_json(self.report/'metrics.json',{'selection':{'selected_hybrid':'hybrid_state','receipt_sha256':self.sha(self.report/'selection.json')},
            'population':{'query_steps':list(range(400,1601,80)),'cutoff':320},
            'provenance':{'plan_sha256':plan_sha,'predictions_sha256':pred_sha,'target_sha256':target_hashes}})

    @staticmethod
    def write_json(path,value):path.write_text(json.dumps(value,sort_keys=True,allow_nan=False))
    @staticmethod
    def sha(path):return digest(path.read_bytes())

    def test_complete_gate_replay_adjustments_and_exact_pair_counts(self):
        result,records=diagnose(self.root,self.report)
        self.assertEqual(len(records),72)
        self.assertLess(result['provenance']['maximum_replay_absolute_error'],1e-12)
        self.assertEqual(result['provenance']['replayed_vectors'],72*(len(fit.METHODS)+2))
        gru=result['summary']['gru']['all'];tcn=result['summary']['tcn']['all']
        self.assertEqual(gru['gates']['loss']['min'],1.)
        self.assertEqual(tcn['gates']['state_gate']['below_0_01_count'],24)
        self.assertGreater(tcn['adjustments']['total_weighted_without_gate']['mean_absolute'],.05)
        self.assertLess(tcn['adjustments']['total_applied_before_floor']['mean_absolute'],1e-6)
        for scope,pairs in [('gru',12),('lstm',12),('tcn',12),('unseen',24)]:
            rank=result['summary'][scope]['all']['method_scores']['recipe_800']['seed_ranking']
            self.assertEqual(rank['seed_pairs'],pairs)
            self.assertEqual(rank['endpoint']['eligible'],pairs)
            self.assertEqual(rank['all_queries']['eligible'],pairs*16)
            self.assertEqual(rank['all_queries']['prediction_ties_half_credit'],pairs*16)
            self.assertEqual(rank['all_queries']['accuracy'],.5)
        self.assertEqual(result['summary']['unseen']['flat']['method_scores']['recipe_800']['seed_ranking']['seed_pairs'],12)
        for r in records:
            a=r['adjustments'];g=r['gates']
            self.assertAlmostEqual(g['state_gate'],g['loss']*g['state_support'])
            self.assertTrue(np.allclose(np.array(a['total_applied_before_floor'])+a['total_suppressed_by_gate'],a['total_weighted_without_gate']))
            gain=result['summary'][r['architecture']]['all']['paired_state_comparisons']['hybrid_primary_vs_hybrid_primary_loss']
            self.assertEqual(len(gain['per_rate_gain']),6)

    def test_gate_formula_and_nonnegative_floor_are_separate(self):
        visible={'architecture':'tcn','lr':.001,'schedule':'flat','loss':[4.-.1*i+.3 for i in range(5)],
                 'state':[{name:99. for name in fit.STATE_NAMES} for _ in range(4)]}
        legacy={'frozen_20':[3.5-.1*i for i in range(16)],'pca':[3.45-.08*i for i in range(16)],'recipe_800':[3.5-.1*i for i in range(16)]}
        d=reconstruct(self.model,visible,legacy)
        self.assertAlmostEqual(d['gates']['loss'],math.exp(-.5*(6.-1.)**2))
        self.assertAlmostEqual(d['gates']['state_support'],math.exp(-.5*(math.log(100)-2.)**2))
        model=copy.deepcopy(self.model);model['hyperparameters']['gate_free_radius']=1000.;model['hyperparameters']['state_free_radius']=1000.
        model['hyperparameters']['state_weight']=.05;model['hyperparameters']['legacy_state_weight']=.05
        visible['loss']=[0.]*5
        d=reconstruct(model,visible,legacy)
        self.assertTrue(all(x==0 for x in d['adjustments']['prediction_effect_after_floor']))
        self.assertGreater(np.mean(d['adjustments']['total_applied_before_floor']),0.)
        self.assertEqual(d['clipping']['primary_floored_points'],16)

    def test_failed_audit_or_missing_selection_never_opens_outcomes(self):
        p=self.report/'audit.json';r=json.loads(p.read_text());r['status']='failed';self.write_json(p,r)
        original=Path.read_bytes
        def guard(path):
            if path.parent==self.root/'targets':raise AssertionError('Outcome accessed before prerequisites')
            return original(path)
        with patch.object(Path,'read_bytes',guard):
            with self.assertRaisesRegex(ValueError,'passed audit'):diagnose(self.root,self.report)
        r['status']='passed';self.write_json(p,r);(self.report/'selection.json').unlink()
        with patch.object(Path,'read_bytes',guard):
            with self.assertRaises(FileNotFoundError):diagnose(self.root,self.report)

    def test_changed_model_or_outcome_fails_without_outputs(self):
        p=self.root/'model.json';original=p.read_bytes();model=json.loads(original);model['hybrid']['hyperparameters']['state_weight']=.5;self.write_json(p,model)
        with self.assertRaisesRegex(ValueError,'Changed sealed artifact'):diagnose(self.root,self.report)
        p.write_bytes(original)
        p=next((self.root/'targets').glob('*.json'));r=json.loads(p.read_text());r['loss'][-1]+=.1;self.write_json(p,r)
        dest=Path(self.temp.name)/'diagnostics'
        with self.assertRaisesRegex(ValueError,'Changed sealed artifact'):write(self.root,dest,self.report)
        self.assertFalse(dest.exists())

    def test_rank_ties_and_no_cross_architecture_pairs(self):
        rows=[{'architecture':a,'lr':.001,'schedule':'flat','seed':s} for a in ('gru','lstm') for s in (0,1)]
        truth=np.array([[1.]*16,[2.]*16,[3.]*16,[3.]*16])
        r=ranking(np.ones((4,16)),truth,rows)
        self.assertEqual(r['seed_pairs'],2);self.assertEqual(r['endpoint']['eligible'],1)
        self.assertEqual(r['endpoint']['actual_ties_excluded'],1);self.assertEqual(r['all_queries']['accuracy'],.5)
        self.assertEqual(ranking(truth,truth,rows)['all_queries']['accuracy'],1.)

    def test_fresh_compact_outputs(self):
        dest=Path(self.temp.name)/'diagnostics';result=write(self.root,dest,self.report)
        self.assertEqual(result['targets'],72)
        lines=(dest/'diagnostics.jsonl').read_bytes();self.assertNotIn(b'\r',lines)
        self.assertEqual(len(lines.splitlines()),72)
        summary=json.loads((dest/'diagnostics.json').read_text());self.assertEqual(summary['status'],'completed')
        with self.assertRaisesRegex(ValueError,'already exist'):write(self.root,dest,self.report)


if __name__=='__main__':unittest.main()

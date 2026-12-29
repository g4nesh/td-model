import json
from pathlib import Path
import unittest

from scripts import scale_plan as plan, scale_policy as p, retrieval_limits


def response(q):
    return dict(query=q, input_tokens=5, output_tokens=1, elapsed_s=.01, answer='A',
                choices=[q['menu'][0]], steps=[dict(probabilities=[1.]+[0.]*(len(q['menu'])-1),
                                                  allowed_mass=.8, position=0)])


class TestScale(unittest.TestCase):
    def test_original_rates(self):
        for n in (60000, 180000):
            ctx = next(c for c in plan.contexts('rates').values() if c['train_bytes'] == n)
            chosen = []
            p.action('reuse_32', ctx, ctx['configs'], lambda i,k: (chosen.append(i) or {'validation':[1.]}),
                     None, None)
            self.assertEqual([ctx['configs'][i]['lr'] for i in chosen],
                             [p.lm.RATES[i] for i in retrieval_limits.static_rates(n)[:6]])

    def test_balanced(self):
        for tier in plan.TIERS:
            contexts = plan.contexts(tier)
            self.assertEqual(sum(c['gpu'] for c in contexts.values()),len(contexts)//2)
            for c in contexts.values():
                self.assertNotEqual(c['seed'], c['deploy_seed'])
                for i in range(12):
                    r = plan.recipe(c,i)
                    self.assertEqual(r['batch']*64*r['steps'],p.FULL)
                    self.assertEqual(r['lr'],p.lm.RATES[p.agent_search.NO_AGENT[i]])

    def test_no_suffix(self):
        cfg = p.configs(True,0)
        c = next(iter(plan.contexts('large').values()))
        seen = []
        def fake(inputs):
            for v in inputs:
                self.assertEqual(v['steps'],6400)
                self.assertEqual(len(v['train']),5)
                self.assertEqual(v['validation'][-1],4)
            return dict(rp_local=[0,1,2,3],reversal_split=[0,1,2,3])
        def peek(i, pct):
            seen.append((i,pct))
            return {k:list(range(1+pct//5)) for k in ('train','validation')}
        p.action('blend50',c,cfg,peek,fake,None)
        self.assertEqual([i for i,pct in seen if pct==100],[0,4,8])
        self.assertEqual([i for i,pct in seen if pct==60],[0,1,4,5,8,9])

    def test_choices_and_costs(self):
        sel = p.frozen.build(json.loads(Path(plan.HISTORY).read_text())) if Path(plan.HISTORY).exists() else None
        for tier in plan.TIERS:
            c = next(iter(plan.contexts(tier).values()))
            bank = [dict(train=[5.6-0.23*k for k in range(21)],
                         validation=[5.6-0.15*k+i*.001 for k in range(21)],
                         seconds=[k+.01 for k in range(21)]) for i in range(12)]
            for name in p.METHODS:
                if not sel and name in p.SCREEN and name not in ('early','qwen','qwen_both'):
                    continue
                d = p.decide(name,c,c['configs'],bank,sel,response)
                self.assertEqual(sum(d['seen']),600)
                self.assertEqual(d['targets'],19660800)
                self.assertEqual(d['choice'],d['seen'].index(100))
                if name in p.SCREEN or name in ('balanced_grid','reuse_32','two_low'):
                    self.assertEqual(d['updates'],25600 if tier!='rates' else 38400)
                self.assertEqual(p.decide(name,c,c['configs'],bank,sel,response,d),d)
                with self.assertRaises(ValueError):
                    p.decide(name,c,c['configs'],bank,sel,response,{**d,'targets':0})

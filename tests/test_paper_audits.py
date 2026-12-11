import json
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from runner.paper_audits import (DATASETS,METHODS,SEEDS,_NaturalE5,method_order,pick_event,
                                 run_e5,run_e6,summarize_e5)


class AuditTests(unittest.TestCase):
    def test_seeds_and_bins(self):
        events=[dict(step=i) for i in (9,13,9830)]
        self.assertEqual(pick_event('q','id',events),pick_event('q','id',events[::-1]))
        ps=[dict(checkpoint_key=str(i),p_S=p,step=s) for i,(p,s) in enumerate([(0,3),(.25,9830),(.5,9),(.75,10),(1,11)])]
        pairs=[dict(checkpoint_key=p['checkpoint_key'],repeat=r,A_correct=int(r in (1,2)),S_correct=int(r!=1),
                    A_tokens=8,S_tokens=11) for p in ps for r in range(1,5)]
        s=summarize_e5(ps,pairs)
        self.assertEqual(s['at_or_after_close_boundary'],1)
        self.assertEqual([b['prefixes'] for b in s['bins']],[2,1,1,1])
        self.assertEqual(s['bins'][0]['both_correct_mean_tokens_saved'],-3)
        self.assertEqual(s['bins'][0]['only_S_rate'],.5)
        with self.assertRaises(ValueError):summarize_e5(ps,pairs[:-1])
        self.assertEqual(method_order(3),METHODS[2:]+METHODS[:2])

    def test_natural_single_action(self):
        class Tok:
            def decode(self,ids,**kwargs):return 'tokens'
        ev=dict(step=1,candidate_token_id=2,observation={'logit_features':{'suppression_alternative_id':3}})
        class Engine:
            eos={4}
            tokenizer=Tok()
            calls=[]
            def run_batch(self,rs):
                self.calls.append(rs)
                if rs[0]['capture']:return [dict(events=[ev],token_ids=[2]) for _ in rs]
                return [dict(events=[],token_ids=[4]) for _ in rs]
        e=Engine()
        with tempfile.TemporaryDirectory() as t:
            n=_NaturalE5(e,Path(t),{},None,None)
            p=dict(prompt_token_ids=[5],prefix_ids=[1],history=[],step=1,candidate=2,alternative=3)
            q=dict(question_id='q')
            rows=n.pair(q,p)
            self.assertEqual([rows[a]['output_ids'] for a in ('A','S')],[[1,2,4],[1,3,4]])
            self.assertTrue(all(r['capture']==False for r in e.calls[-1]))
            self.assertEqual(len({r['id'] for batch in e.calls for r in batch}),4)
            with self.assertRaisesRegex(ValueError,'drift'):n.pair(q,dict(p,candidate=0))

    def test_run_e5_selection_and_resume(self):
        class Fake:
            batch_size=8
            runs=0
            arms=0
            sessions=0
            fail=True
            @contextmanager
            def session(self,seed):
                self.sessions+=1
                yield self
            def trunks(self,qs):
                if self.fail and qs[0]['pool_order']==9:
                    raise RuntimeError('simulated offline')
                self.runs+=len(qs)
                return [dict(events=[] if q['pool_order']%2 else [dict(candidate_token_id=2,step=1,
                       observation=dict(logit_features=dict(suppression_alternative_id=3)))],
                       prompt_token_ids=[7],token_ids=[9,2]) for q in qs]
            def score(self,e):return .75
            def pair(self,q,p):
                self.arms+=2
                return {a:dict(G_main=4,question_id=q['question_id']) for a in ('A','S')}
        with tempfile.TemporaryDirectory() as t:
            pool=[dict(question_id=f'q/{i}',pool_order=i) for i in range(1,501)]
            b=Fake()
            def run():return run_e5(t,'qwen3-8b',pool,b,grade=lambda q,r:dict(correct=1),repeat_seeds=SEEDS,identity={})
            with self.assertRaisesRegex(RuntimeError,'offline'):run()
            b.fail=False
            out=run()
            self.assertEqual((out['prefixes'],out['pairs'],b.runs,b.arms),(100,400,200,800))
            sessions=b.sessions
            b.batch_size=13
            self.assertEqual(run(),out)
            self.assertEqual(b.sessions,sessions)
            self.assertEqual(b.arms,800)

    def test_e6_warmup_and_whole_block_retry(self):
        class Fake:
            checkpoint=None
            calls=[]
            resets=0
            fail=True
            @contextmanager
            def session(self,seed,concurrency):yield self
            def reset_prefix_cache(self):self.resets+=1;return True
            def monitor(self):return self
            def __enter__(self):return self
            def __exit__(self,*a):pass
            def report(self):return {'samples':1}
            def run(self,m,qs,**kw):
                self.calls.append(len(qs))
                for i,q in enumerate(qs):
                    if self.fail and i==7:raise RuntimeError('interrupted')
                    yield dict(question_id=q['question_id'],started_ns=(i//8)*100+i%8,
                               finished_ns=(i//8)*100+i%8+80,G_main=6,G_estimate=2,G_probe=1)
        with tempfile.TemporaryDirectory() as t:
            qs=[dict(question_id=f'q{i}',timing_order=i+1,paper_dataset=DATASETS[i%5]) for i in range(50)]
            b=Fake()
            def run():return run_e6(t,'qwen3-8b','TALE-EP',8,1,qs,b,seed=SEEDS[0],hardware={'id':'cpu-fixture'},identity={})
            with self.assertRaisesRegex(RuntimeError,'interrupted'):run()
            self.assertEqual(len(list(Path(t).rglob('interrupted.json'))),1)
            b.fail=False;s=run()
            self.assertEqual(s['summary']['generated_tokens'],450)
            self.assertEqual(s['summary']['actual_peak_concurrency'],8)
            run()
            self.assertEqual(b.calls,[1,50,1,50])
            self.assertEqual(b.resets,2)

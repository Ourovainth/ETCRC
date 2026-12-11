import json
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from runner.paper_audits import (DATASETS,METHODS,SEEDS,_NaturalE5,method_order,pick_event,
                                 run_e5,run_e6,summarize_e5)


def prefill_checks():
    from runner.paper_store import digest
    checks=[]
    for tags in (('0-0',),('1-1',),('2-0','2-1')):
        for tag in tags:
            i=int(tag[-1])
            checks.append(dict(tag=tag,prompt=[i],returned_prompt=[i],batch=list(tags),raw=i,projected=i,tokens=[i],
                max_logit_error=0,hidden_sha256=digest([i]),relative_hidden_l2=0.0,other_prompt_l2=1.0))
    return checks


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

    def test_empty_selection_requires_all_frozen_candidate_receipts(self):
        from runner.paper_audits import _panel,_verified_points,_save,_filehash,_hash,build_audit_reports
        from runner.profiles import PAPER_DIR
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            base=root/'E5_score/qwen3-8b'
            _save(base/'panel/selected.json',{'points':[]})
            self.assertEqual(build_audit_reports(root)['E5']['complete'],0)
            from unittest.mock import patch
            import hashlib
            inventory=[dict(question_id=str(i),pool_order=i,question='q',normalized_question_sha256=hashlib.sha256(b'q').hexdigest()) for i in range(1,501)]
            index=[{k:str(v) for k,v in q.items() if k!='question'} for q in inventory]
            _save(base/'panel/pool.json',inventory)
            ordered=[(q['question_id'],q['pool_order']) for q in inventory]
            ident=dict(pool_index_digest=_hash(ordered),pool_digest=_hash(inventory))
            hashes={}
            for qid,i in ordered:
                name=f'candidate-{i:04d}.json'
                f=base/'panel'/name
                _save(f,dict(question_id=qid,pool_order=i,point=None,trunk=dict(events=[],prompt_token_ids=[2],token_ids=[151645],trace=[[151645,1,151645,1,False,False]]),execution=dict(host_digest='h')))
                hashes[name]=_filehash(f)
            selection=dict(scanned=500,no_event=500,shortfall=100,target=100,points=[],candidate_sha256=hashes)
            def replay():
                with patch('runner.paper_audits._panel',return_value=({},index)):
                    return _verified_points(base,'qwen3-8b',ident,selection,lambda f:json.loads(f.read_text()),None,lambda h:None)
            self.assertEqual(replay(),[])
            hashes['candidate-0500.json']='wrong'
            with self.assertRaisesRegex(ValueError,'hash'):replay()

    def test_e5_report_replays_one_prefix_and_retracts_conflicted_figure(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        import hashlib,sys
        from runner.paper_audits import _hash,_save,build_audit_reports
        from runner.profiles import PAPER_MODELS,paper_config
        model='qwen3-8b'
        rev=PAPER_MODELS[model]['revision']
        src=paper_config(dict(revision=rev),model,'collect_natural_b16384')['source']
        cand=src['trigger_ids'][0];eos=src['eos_ids'][0]
        ev=dict(step=0,candidate_token_id=cand,observation=dict(logit_features=dict(suppression_alternative_id=2)))
        class Backend:
            batch_size=16
            @contextmanager
            def session(self,seed):yield self
            def score(self,e):return .5
            def trunks(self,qs):
                out=[]
                for q in qs:
                    hits=q['pool_order']==1
                    ids=[cand,eos] if hits else [eos]
                    out.append(dict(events=[ev] if hits else [],prompt_token_ids=[3],token_ids=ids,
                        trace=[[i,0,i,0,False,i==cand] for i in ids]))
                return out
            def pair(self,q,p):
                return {a:dict(question_id=q['question_id'],G_main=2,output_ids=[i,eos],
                    prompt_token_ids=[3],requested_action=a,action_token=i,replay=dict(token_ids=[cand],events=[ev]),
                    continuation=dict(token_ids=[eos])) for a,i in [('A',cand),('S',2)]}
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);b=Backend()
            host=dict(release='lock',model=model,revision=rev)
            h=_hash(host);uid='a'*32
            pre=dict(model_key=model,engine='natural',host_digest=h,engine_instance=uid,checks=prefill_checks(),
                     schema='paper-engine-prefill-v1',revision=rev,batch_checked=True)
            b.engine=SimpleNamespace(prefill=pre)
            _save(root/'release/hosts'/h/'environment.json',host)
            _save(root/'release/hosts'/h/'prefill'/(uid+'.json'),pre)
            pool=[dict(pool_order=i,question_id=str(i),question='q',reference='1',normalized_question_sha256=hashlib.sha256(b'q').hexdigest()) for i in range(1,501)]
            index=[{k:str(q[k]) for k in ('pool_order','question_id','normalized_question_sha256')} for q in pool]
            run_e5(root,model,pool,b,grade=lambda q,r:dict(correct=1),repeat_seeds=SEEDS,
                identity=dict(host_digest=h,campaign='camp',release_digest='lock',checkpoint_sha256='c'))
            with patch.dict(sys.modules,{'runner.policy':SimpleNamespace(Actor=lambda p:None)}),patch.object(_NaturalE5,'score',return_value=.5),patch('runner.paper_audits._panel',return_value=({},index)):
                def build(conflicts=()):
                    return build_audit_reports(root,campaign='camp',lock='lock',checkpoints={model:('fixture','c')},conflicts=conflicts)
                self.assertEqual(build()['E5']['complete'],1)
                fig=root/f'reports/E5/{model}.svg'
                self.assertTrue(fig.is_file())
                self.assertEqual(build([f'release/hosts/{h}/prefill/{uid}.json'])['E5']['complete'],0)
                self.assertFalse(fig.exists())
                changed=dict(pre,checks=[dict(x,max_logit_error=.1) for x in pre['checks']])
                _save(root/'release/hosts'/h/'prefill'/(uid+'.json'),changed)
                self.assertEqual(build()['E5']['complete'],0)
                gap=json.loads((root/'reports/E5/summary.json').read_text())['missing']
                self.assertIn('changed prefill',next(r['reason'] for r in gap if r['model']==model))

    def test_e6_warmup_and_whole_block_retry(self):
        class Fake:
            from runner.profiles import PAPER_MODELS
            prefill=dict(engine='online',model_key='qwen3-8b',revision=PAPER_MODELS['qwen3-8b']['revision'],schema='paper-engine-prefill-v1',
                         host_digest='test',engine_instance='0'*32,batch_checked=True,checks=prefill_checks())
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
            def prepare_timing(self,m,ck):return dict(method=m,actor_preloaded=False)
            def report(self):return dict(samples=2,exclusive=False,error=None,peak_used_MiB_by_device={'gpu':42},
                process_samples=[dict(utc_ns=t,exclusive=False,processes=[dict(gpu='gpu',owned=False,pid=17)]) for t in (1,2**63)])
            def run(self,m,qs,**kw):
                self.calls.append(len(qs))
                for i,q in enumerate(qs):
                    if self.fail and i==7:raise RuntimeError('interrupted')
                    yield dict(question_id=q['question_id'],stage='E6',repeat=1,method=m,engine_instance=self.prefill['engine_instance'],started_ns=(i//8)*100+i%8,
                               finished_ns=(i//8)*100+i%8+80,G_main=6,G_estimate=2,G_probe=1,
                               output_ids=[1]*6,calls=[dict(call_id=f'c{j:04d}',role=k,ids=[1]*n,output_ids=[1]*n)
                                   for j,(k,n) in enumerate([('main',6),('estimate',2),('probe',1)])])
        with tempfile.TemporaryDirectory() as t:
            from runner.paper_audits import _panel,_hash,_save,load_e6_panel,build_audit_reports
            from runner.profiles import PAPER_DIR,ROOT
            from runner.paper_transfer import export_bundle,import_bundle
            from unittest.mock import patch
            spec,index=_panel(PAPER_DIR,'e6_timing')
            rows=[dict(question_id=q['question_id'],dataset=q['dataset']) for q in index]
            from runner.paper_store import contract,json_rows
            actual=ROOT/'data'/contract()['panels']['gpqa_options_revision']['evaluation_file']
            if actual.is_file():rows=json_rows(actual)
            qs=load_e6_panel(PAPER_DIR,rows)
            hw={'id':'cpu-fixture'}
            host=dict(release='lock',model='qwen3-8b',environment=hw,revision=Fake.prefill['revision'])
            host_id=_hash(host)
            _save(Path(t)/'release/hosts'/host_id/'environment.json',host)
            Fake.prefill['host_digest']=host_id
            _save(Path(t)/'release/hosts'/host_id/'prefill'/(Fake.prefill['engine_instance']+'.json'),Fake.prefill)
            ident=dict(host_digest=host_id,release_digest='lock',campaign='campaign',checkpoint_sha256=None)
            b=Fake()
            def run():return run_e6(t,'qwen3-8b','TALE-EP',8,1,qs,b,seed=SEEDS[0],hardware=hw,identity=ident)
            with self.assertRaisesRegex(RuntimeError,'interrupted'):run()
            self.assertEqual(len(list(Path(t).rglob('interrupted.json'))),1)
            b.fail=False;s=run()
            self.assertEqual(s['summary']['generated_tokens'],450)
            self.assertEqual(s['summary']['actual_peak_concurrency'],8)
            run()
            self.assertEqual(b.calls,[1,50,1,50])
            self.assertEqual(b.resets,2)
            self.assertFalse(s['summary']['comparable'])
            from runner.paper_audits import verify_timing_payload
            f=next(Path(t).rglob('COMPLETE.json'))
            record=json.loads(f.read_text())
            ids=[q['question_id'] for q in qs]
            verify_timing_payload(f,record,ids)
            if actual.is_file():self.assertEqual(_hash(qs),spec['panel_digest'])
            with tempfile.TemporaryDirectory() as outer,patch('runner.paper_audits._panel',return_value=(dict(spec,panel_digest=_hash(qs)),index)):
                bundle=Path(outer)/'bundle'
                dest=Path(outer)/'received'
                export_bundle(Path(t),bundle,[str(f.parent.relative_to(t))],release_digest='lock',campaign_id='campaign')
                import_bundle(bundle,dest,release_digest='lock',campaign_id='campaign')
                out=build_audit_reports(dest,lock='lock',campaign='campaign',evaluation_rows=rows)
                report=json.loads((dest/'reports/E6/summary.json').read_text())
                self.assertEqual(out['E6']['complete'],1,[r for r in report['missing'] if r.get('reason')])
                self.assertFalse(report['complete'][0]['comparable'])
                out=build_audit_reports(dest,lock='lock',campaign='other-campaign',evaluation_rows=rows)
                self.assertEqual(out['E6']['complete'],0)
                out=build_audit_reports(dest,lock='lock',campaign='campaign',evaluation_rows=rows,
                    conflicts=['E6_runtime/qwen3-8b/hardware.json'])
                self.assertEqual(out['E6']['complete'],0)
            with self.assertRaisesRegex(ValueError,'provenance'):verify_timing_payload(f,record,ids[::-1])
            rows_path=f.parent/next(key for key in record['files'] if key.endswith('/answers.json'))
            rows=json.loads(rows_path.read_text())
            rows[0]['calls'][0]['output_ids']=[]
            rows_path.write_text(json.dumps(rows))
            with self.assertRaisesRegex(ValueError,'ledger'):verify_timing_payload(f,record,ids)

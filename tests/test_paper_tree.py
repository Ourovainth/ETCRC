"""Protocol regressions with deterministic synthetic logits. No GPU or model needed."""
import json
import tempfile
from paper_test_host import fixture_shard,fixture_collection,fixture_natural_prefill
from runner.profiles import PAPER_MODELS
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from runner import paper_tree as pt
from runner.policy import Actor, cheap_from_observation, cheap_tensor
from treecore.greedy_stage1 import raw_features, precommit_features
from treecore.main_tree import MainTreeDecoder


class TestGraderFixture:
    """Keep synthetic tree tests runnable without a separate DEER installation."""
    __test__ = False
    def __enter__(self): return self
    def __exit__(self, *args): pass
    def start(self): pass
    def __call__(self, q, ans):
        return dict(question_id=q['question_id'], correct=0, grader_version=pt.GRADER_VERSION,
                    status='graded', termination=ans['termination'])


class Tokenizer:
    def encode(self, text, **kwargs):
        import re
        return [['Wait','okay','</think>','EOS','prompt'].index(t)
                for t in re.findall('Wait|okay|</think>|EOS|prompt', text)]
    def decode(self, ids, **kw):
        return ''.join({0:'Wait',1:'okay',2:'</think>',3:'EOS',4:'prompt'}[t] for t in ids)


class FakeEngine:
    """The last alternative ends branches early. The trunk can have no events."""
    def __init__(self,runtime,profile,out,**kw):
        self.prefill=fixture_natural_prefill(runtime,kw['batch_size'])
        self.tokenizer=Tokenizer()
        self.root=out
        self.active=[]
        self.dec=MainTreeDecoder(out,None,None,dict(profile,paper_capture=True),None)
    def add(self,r):
        self.active.append(r)
    def step(self):
        batch,self.active=self.active,[]
        out=[]
        for r in batch:
            ids=list(r['prefix_ids']); hist=list(r['history']); trace=[]; events=[]
            while not ids or ids[-1]!=3:
                step=len(ids)
                top=(0 if step<6 else 2) if r['prompt_token_ids']==[4] and 1 not in ids and step<7 else 3
                z=torch.full((5,),float('-inf'));z[top]=1.
                if step!=1: z[1]=0.
                if top==0:
                    h=torch.arange(40).float()+step
                    tap=type('Tap',(),dict(norm_h=h,head_h=h,head_logits=z))
                    obs=self.dec.capture(Path(r['folder'])/'events'/f'{step:06}',z,tap,step,len(r['prompt_token_ids']),
                                         hist,dict(candidate_token_id=top,candidate_raw_logit=1.))
                    events.append(dict(step=step,candidate_token_id=top,observation=obs))
                    hist.append(dict(step=step,candidate_token_id=top))
                trace.append((top,1.,top,1.,False,top==0))
                ids.append(top)
            if ids[-2:-1]!=[2]:
                ids.append(3)
                trace.append((3,1.,3,1.,False,False))
            cfg = dict(formal_main_budget=16384,think_ratio=.6,context=32768,source=self.dec.protocol)
            full, _, transition = pt.handoff(self.tokenizer,cfg,r['prompt_token_ids'],ids[:-1])
            out.append(dict(id=r['id'],trace=trace,events=events,num_cached_tokens=0,
                            transition=dict(transition,answer_tokens=1),prefill_requests=2,
                            prefill_tokens=1+len(r['prefix_ids'])+len(full),cache_sequence_length=len(full)))
        return out


class PaperTreeTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(pt,'Grader',TestGraderFixture))
        patcher=patch.dict(PAPER_MODELS,{'toy':{'revision':'abc','hidden_size':40}})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_collection_views_fitting_and_resume(self):
        rows=[dict(question_id=str(i),group_id=str(i),partition='train',reference='1',difficulty_level=1) for i in range(2)]
        runtime=dict(revision='abc')
        profile=dict(hidden_size=40,trigger_ids=[0],close_think_id=2,eos_ids=[3])
        with tempfile.TemporaryDirectory() as td, patch.object(pt,'NaturalEngine',FakeEngine):
            root=Path(td)/'archive'
            runtime,origin=fixture_collection(td)
            kw=dict(**origin,model_key='toy',profile=profile,depth=4,encode_prompt=lambda t,q:[4] if q['question_id']=='0' else [1])
            pt.collect(runtime,root,rows,**kw)
            p=root/'0000'/'result.json'
            receipt=pt.read(p)
            archive=pt.read(p.parent/receipt['attempt']/'view.json')
            k1=pt.read(root/'views/k1/0000.json')
            k4=pt.read(root/'views/k4/0000.json')
            self.assertEqual(set(k1['nodes']),{r['node_id'] for r in k1['roots']})
            self.assertLess(len(k1['nodes']),len(k4['nodes']))
            self.assertFalse(list(root.rglob('raw_logits.f32.bin')))
            self.assertTrue(all('raw_logits' not in f and f['logit_storage']==pt.COMPACT_LOGITS for f in archive['features']))
            self.assertTrue(any(e['fallback_reason'] for e in archive['edges']))
            for leaf in k1['paths']:
                carrier=archive['carriers'][leaf['carrier_id']]
                r=next(r for r in k1['roots'] if r['root_id']==leaf['root_id'])
                expected=[0]*6+[2,3] if leaf['actual_actions']=='A' or r['step']==1 else [0]*r['step']+[1,3,3]
                self.assertEqual(carrier['token_ids'],expected)
            self.assertEqual(pt.read(root/'0001/result.json')['cost']['roots'],0)
            for fam in ['full_hidden','cheap']:
                out=Path(td)/fam
                result=pt.fit(root,out,depth=1,family=fam,model_key='toy',revision='abc',expected_questions=2,**origin)
                self.assertEqual(result['eligible_questions'],1)
                self.assertGreater(pt.read(out/'training.json')['elapsed_seconds'],0)
                from runner import paper_campaign as pc
                row=dict(config_id='toy',model_key='toy',train_depth='1',feature_family=fam,
                         train_archive='results/paper-v0.2/{campaign_id}/k4',
                         controller_dir='results/paper-v0.2/{campaign_id}/controller')
                base=Path(td)
                if not (base/'k4').exists():(base/'k4').symlink_to(root)
                (base/'controller').mkdir(exist_ok=True)
                link=base/'controller/fit'
                link.unlink(missing_ok=True);link.symlink_to(out)
                with patch.dict(pc.PAPER_MODELS,{'toy':{'revision':'abc','hidden_size':40}}), patch.object(pc,'contract',return_value={'panels':dict(
                        train_ids_sha256=pt.sha([r['question_id'] for r in rows]),train_rows_sha256=pt.sha(rows))}):
                    # Selection/validation launches do not reopen full physical trees or carrier outcomes.
                    from runner.paper_collection_proof import CollectionProof
                    from runner import paper_collection_proof
                    with patch.object(CollectionProof,'question',side_effect=AssertionError('reopened physical archive')),patch.object(
                            paper_collection_proof,'verify_receipt',wraps=paper_collection_proof.verify_receipt) as checks:
                        self.assertEqual(pc.candidates(base,row,'freeze','campaign'),result['models'])
                        self.assertEqual(checks.call_count,1)
                    with self.assertRaisesRegex(ValueError,'campaign or release'):
                        pc.candidates(base,row,'freeze','another')
                    with patch.object(pc,'contract',return_value={'panels':dict(train_ids_sha256=pt.sha(['other']),
                            train_rows_sha256=pt.sha(rows))}), self.assertRaisesRegex(ValueError,'frozen training panel'):
                        pc.candidates(base,row,'freeze','campaign')
                    with self.assertRaisesRegex(ValueError,'configuration mismatch'):
                        pc.candidates(base,dict(row,train_depth='2'),'freeze','campaign')
                    valid=[dict(question_id='q')]
                    if fam=='full_hidden':
                        for c in result['models']:
                            for rep in (1,2,3):
                                key=pc.ident('freeze','campaign',row,'validation','MATH_validation',rep,valid,c['sha256'])
                                shard=base/'controller'/'validation'/c['name']/f'r{rep:02d}'/'shards/s0000'
                                fixture_shard(base,shard,key,0,valid,lambda qs:iter([dict(question_id='q',visible='42',
                                    G_main=1,G_probe=0,G_estimate=0,calls=[dict(role='main',ids=[42])],events=[])]),
                                    lambda q,a:dict(question_id='q',correct=1))
                        pc.validate_receipts(base,row,valid,'freeze','campaign')
                        self.assertEqual(pc.selected(base,row,'freeze','campaign',valid)['epoch'],40)
                        (shard/'COMPLETE.json').unlink()
                        with self.assertRaises(FileNotFoundError):
                            pc.selected(base,row,'freeze','campaign',valid)
                self.assertEqual([m['epoch'] for m in result['models']],[40,160,600])
                actor=Actor(out/'e600.pt')
                self.assertTrue(actor.dynamic)
                self.assertEqual(result['recipe']['lambda_train'],1/40960)
                context=np.array([0,0,0,1,0,0,0],dtype=np.float32)
                score=actor.predict(np.zeros(40),np.zeros(19),context=context)
                self.assertTrue(0<=score<=1)
            p.unlink()
            pt.collect(runtime,root,rows,**kw)
            self.assertEqual(pt.read(p)['archive_sha256'],receipt['archive_sha256'])
            with self.assertRaises(ValueError):
                pt.collect(dict(revision='wrong'),root,rows,**kw)
            blob=root/next(iter(archive['features']))['hidden']['file']
            blob.write_bytes(b'wrong hidden data')
            with self.assertRaisesRegex(ValueError,'checksum mismatch'):
                pt.collect(runtime,root,rows,**kw)

    def test_k5_shared_views_and_dynamic_fit(self):
        from scripts.verify_archive import verify_tree
        rows=[dict(question_id=str(i),group_id=str(i),partition='train',reference='1',difficulty_level=1)
              for i in range(5)]
        with tempfile.TemporaryDirectory() as td, patch.object(pt,'NaturalEngine',FakeEngine):
            root=Path(td)/'collection/toy/k5'
            runtime,origin=fixture_collection(td)
            opts=dict(**origin,model_key='toy',encode_prompt=lambda t,q:[4],
                      profile=dict(hidden_size=40,trigger_ids=[0],close_think_id=2,eos_ids=[3]))
            with self.assertRaisesRegex(ValueError,'Invalid training collection'):
                pt.collect(runtime,root,rows,depth=6,**opts)
            pt.collect(runtime,root,rows,depth=5,**opts)
            result=root/'0000/result.json'
            receipt=pt.read(result)
            archive=pt.read(result.parent/receipt['attempt']/'view.json')
            self.assertEqual(archive['depth'],5)
            self.assertEqual(verify_tree(result),len(archive['q_labels'])+len(archive['v_labels']))
            self.assertEqual(set(receipt['views']),{f'k{k}' for k in range(1,6)})
            for k in range(1,6):
                path=root/f'views/k{k}/0000.json'
                view=pt.read(path)
                self.assertEqual(pt.file_sha(path),receipt['views'][f'k{k}'])
                self.assertEqual(view['archive_sha256'],receipt['archive_sha256'])
                self.assertEqual(view['paths'],pt.extract_view(archive,k)['paths'])
                self.assertEqual(max(len(p['nodes']) for p in view['paths']),k)
            out=Path(td)/'fit'
            fit=pt.fit(root,out,depth=5,family='full_hidden',model_key='toy',revision='abc',
                       expected_questions=len(rows),expected_panel=rows,**origin)
            self.assertEqual((fit['depth'],fit['eligible_questions']),(5,len(rows)))
            self.assertEqual([c['epoch'] for c in fit['models']],[40,160,600])
            self.assertEqual(pt.read(out/'training.json')['view_sha256'],
                             [pt.file_sha(root/f'views/k5/{i:04d}.json') for i in range(len(rows))])
            self.assertTrue(Actor(out/'e160.pt').dynamic)

    def test_multi_attempt_origins_and_standalone_delivery(self):
        from runner.paper_transfer import export_bundle,import_bundle
        from runner.paper_store import put,read
        class Interrupted(FakeEngine):
            def step(self):
                if any(r['prefix_ids'] for r in self.active):raise RuntimeError('interrupted fork')
                return super().step()
        with tempfile.TemporaryDirectory() as t:
            base=Path(t)/'campaign'
            archive=base/'collection/toy/k2'
            runtime,origin=fixture_collection(base)
            opts=dict(**origin,model_key='toy',depth=2,profile=dict(hidden_size=40,trigger_ids=[0],close_think_id=2,eos_ids=[3]),
                      encode_prompt=lambda tok,q:[4])
            rows=[dict(question_id='q',group_id='q',partition='train',reference='1',difficulty_level=1)]
            with patch.object(pt,'NaturalEngine',Interrupted),self.assertRaisesRegex(RuntimeError,'interrupted fork'):
                pt.collect(runtime,archive,rows,**opts,batch_size=1)
            first=next(archive.rglob('outcome.json'))
            original=read(first)['producer']
            second_runtime,_=fixture_collection(base,host_name='second-host')
            with patch.object(pt,'NaturalEngine',FakeEngine):
                pt.collect(second_runtime,archive,rows,**opts,batch_size=3)
            receipt=read(archive/'0000/result.json')
            self.assertIn(original,receipt['producers'])
            self.assertEqual({p['concurrency'] for p in receipt['producers']},{1,3})
            self.assertEqual(len({p['host_digest'] for p in receipt['producers']}),2)
            src='collection/toy/k2/0000/result.json'
            identity=dict(campaign_id='campaign',release_digest='freeze')
            bundle=Path(t)/'bundle'
            manifest=export_bundle(base,bundle,[src],**identity)
            for p in receipt['producers']:
                member=f"release/hosts/{p['host_digest']}/prefill/{p['engine_instance']}.json"
                self.assertEqual(manifest['objects'][member]['sha256'],p['prefill_sha256'])
            self.assertEqual(import_bundle(bundle,Path(t)/'dest',**identity)['status'],'accepted')
            for change in [dict(campaign_id='other'),dict(release_digest='other')]:
                with self.assertRaisesRegex(ValueError,'campaign or release'):
                    export_bundle(base,Path(t)/'other',[src],**(identity|change))
            fit=dict(**origin,model_key='toy',revision='abc',depth=1,family='Cheap',expected_questions=1)
            old_prefill=Path(runtime['_prefill_dir'])/(original['engine_instance']+'.json')
            raw=old_prefill.read_bytes()
            pre=read(old_prefill);pre['engine']='online';put(old_prefill,pre)
            with self.assertRaisesRegex(ValueError,'prefill checksum'):
                pt.fit(archive,base/'fit',**fit)
            from runner.paper_collection_proof import CollectionProof
            proof=CollectionProof(base,read(archive/'manifest.json'),'campaign','freeze')
            rehashed=dict(original,prefill_sha256=pt.file_sha(old_prefill))
            with self.assertRaisesRegex(ValueError,'Prefill identity'):
                proof.engine(rehashed)
            old_prefill.write_bytes(raw)
            with self.assertRaisesRegex(ValueError,'concurrency mismatch'):
                proof.engine(dict(original,concurrency=2))
            bad=read(first);bad['producer']=receipt['producers'][0] if receipt['producers'][0]!=original else receipt['producers'][1]
            put(first,bad)
            with self.assertRaisesRegex(ValueError,'archived outcome'):
                pt.fit(archive,base/'fit',**fit)

    def test_cheap_pairing_on_empty_support_and_ties(self):
        for raw in ([3.,3.,2.,2.],[4.,3.,-float('inf'),-float('inf')]):
            z=torch.tensor(raw)
            d={'candidate_token_id':0,'candidate_raw_logit':raw[0]}
            diag={**raw_features(z,{0,1},d),**d}
            obs=dict(features=precommit_features(300,16384,0,([1,200],[0,1]),False,diag),logit_features=diag)
            offline=cheap_from_observation(obs,'wait')
            online=cheap_tensor(z[None,:],[0],[0,1],[0],[300],[[(1,0),(200,1)]])[0].numpy()
            np.testing.assert_allclose(offline,online,rtol=1e-6,atol=1e-6)

    def test_shared_pca_fit_artifact(self):
        rows=[dict(question_id=str(i),group_id=str(i),partition='train',reference='1',difficulty_level=1) for i in range(20)]
        with tempfile.TemporaryDirectory() as td, patch.object(pt,'NaturalEngine',FakeEngine):
            root=Path(td)/'archive'
            runtime,origin=fixture_collection(td)
            pt.collect(runtime,root,rows,**origin,model_key='toy',depth=1,encode_prompt=lambda t,q:[4],
                       profile=dict(hidden_size=40,trigger_ids=[0],close_think_id=2,eos_ids=[3]))
            args=dict(depth=1,model_key='toy',revision='abc',expected_questions=len(rows),**origin)
            for i,pair in enumerate([('PCA32','PCA32+Cheap'),('PCA32+Cheap','PCA32')]):
                first=pt.fit(root,Path(td)/f'first{i}',family=pair[0],**args)
                with patch('scipy.linalg.eigh',side_effect=AssertionError('duplicate PCA fit')):
                    second=pt.fit(root,Path(td)/f'second{i}',family=pair[1],**args)
                self.assertEqual(first['shared_pca_sha256'],second['shared_pca_sha256'])
                self.assertEqual(first['shared_pca_sha256'],pt.file_sha(root/'transforms/k1/pca32.npz'))
                import shutil
                shutil.rmtree(root/'transforms')

    def test_pca_matching_heads(self):
        rng=np.random.default_rng(4)
        h=rng.normal(size=(50,40)).astype('float32'); c=rng.normal(size=(50,19)).astype('float32')
        x,p=pt.preprocess(h,c,'PCA32')
        with patch('scipy.linalg.eigh',side_effect=AssertionError('second PCA fit')):
            both,p2=pt.preprocess(h,c,'PCA32+Cheap',shared=p)
        np.testing.assert_array_equal(x,both[:,:32])
        np.testing.assert_array_equal(p['basis'],p2['basis'])
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'candidate.pt'; np.savez(path.parent/'prep.npz',**p2)
            net=torch.nn.Linear(51,1)
            torch.save(dict(method='PaperLinearTree-v0.2',weights=net.state_dict(),family='PCA32+Cheap',
                            dimension=51,prep_sha256=pt.file_sha(path.parent/'prep.npz')),path)
            scores=Actor(path).predict_tensor(torch.from_numpy(h),torch.from_numpy(c))
            actor=Actor(path)
            with self.assertRaisesRegex(ValueError,'Nonfinite controller score'):
                actor.predict_tensor(torch.full((1,40),torch.inf),torch.zeros((1,19)))
            torch.testing.assert_close(scores,net(torch.from_numpy(both)).flatten().sigmoid())

    def test_worker_ignores_answer_triggers_from_the_boundary(self):
        from runner.carrier_hook import CarrierControls
        from types import SimpleNamespace as NS
        worker=CarrierControls()
        model=NS(compute_logits=lambda h:h.clone(),lm_head=NS(weight=torch.eye(5)))
        worker.get_model=lambda:model
        with tempfile.TemporaryDirectory() as td:
            spec=dict(offset=9830,closed=True,history=[],folder=td,prompt_length=10,call_key='prefix')
            req=NS(sampling_params=NS(extra_args={'carrier':spec}),num_tokens=4,prompt_token_ids=[4]*4)
            worker.model_runner=NS(input_batch=NS(req_ids=['internal-id']),requests={'internal-id':req},seq_lens=NS(np=[4]))
            worker.install_carriers(td,dict(source=dict(trigger_ids=[0],close_think_id=2,eos_ids=[3]),
                                            formal_main_budget=16384,think_ratio=.6))
            for i,token in enumerate([0,0,2,0,3]):
                scores=torch.zeros(1,5);scores[0,token]=3
                req.num_tokens=4+i;worker.model_runner.seq_lens.np=[4+i]
                torch.testing.assert_close(model.compute_logits(scores),scores)
            trace,events=worker.pop_carrier('prefix')
            self.assertEqual([e['step'] for e in events],[])
            self.assertEqual([s[4] for s in trace],[False]*5)
            self.assertEqual([s[5] for s in trace],[False]*5)

    def test_prefill_reprojection_and_batch_matches_solo(self):
        from runner.paper_prefill import capture,verify
        from types import SimpleNamespace as N
        prompts=[[2,3],[1]]
        # Both prompts greedily choose token 0. Swapping their hidden rows must still fail.
        h=torch.tensor([[4.,1.],[3.,-1.]])
        model=N(lm_head=torch.nn.Linear(2,2,bias=False))
        with torch.no_grad():model.lm_head.weight.copy_(torch.eye(2))
        records={}
        for idx,group in enumerate([[0],[1],[0,1]]):
            tags=[f'{idx}-{i}' for i in group]
            req={t:N(prompt_token_ids=prompts[i],sampling_params=N(extra_args={'paper_prefill':t})) for t,i in zip(tags,group)}
            w=N(paper_prefills={},model_runner=N(input_batch=N(req_ids=tags),requests=req))
            self.assertTrue(capture(w,model,h[group],h[group].clone()))
            for t,i in zip(tags,group):
                records[t]=dict(w.paper_prefills[t],returned_prompt=prompts[i],tokens=[0])
        self.assertEqual(len(verify(records,prompts,True)),4)
        self.assertEqual(len(verify(records,prompts,False)),2)
        records['2-0']['hidden'],records['2-1']['hidden']=records['2-1']['hidden'],records['2-0']['hidden']
        with self.assertRaisesRegex(ValueError,'Batched hidden'):
            verify(records,prompts,True)
        with self.assertRaises(AssertionError):
            capture(w,model,h,h.flip(0))

    def test_hand_computed_k2_expectation_and_gradient(self):
        # A terminates. S reaches a state in which both requests share one continuation.
        from runner.policy import path_probabilities
        logits=torch.logit(torch.tensor([.25,.8],dtype=torch.float64)).requires_grad_()
        mass=path_probabilities(logits,torch.tensor([[0,0],[0,1],[0,1]]),
                                torch.tensor([[False,False],[True,False],[True,True]]),
                                torch.tensor([[True,False],[True,True],[True,True]]))
        torch.testing.assert_close(mass,torch.tensor([.75,.05,.20],dtype=mass.dtype))
        utility=mass@torch.tensor([.8,-.2,-.2],dtype=mass.dtype)
        self.assertAlmostEqual(float(utility.detach()),.55)
        utility.backward()
        torch.testing.assert_close(logits.grad,torch.tensor([-.1875,0.],dtype=mass.dtype))

    def test_full_vocabulary_reference_matches_compact_ties_and_empty_support(self):
        from treecore.greedy_stage1 import (argmax_action,raw_features,compact_logit_stats,
                                           compact_action,COMPACT_LOGITS)
        for raw,triggers in [([5.,5.,3.,3.],{0,1}),([2.,2.,2.,2.],{0,1}),
                             ([5.,4.,-float('inf'),-float('inf')],{0,1}),
                             ([-float('inf'),-4.,-float('inf'),-20.],{1}),
                             ([2.],{0})]:
            z=torch.tensor(raw)
            old=argmax_action(z,triggers,'Suppress')
            want=raw_features(z,triggers,old)
            d=compact_logit_stats(z,triggers,old)
            for k,v in want.items():
                if isinstance(v,float): self.assertAlmostEqual(d[k],v,places=12)
                else: self.assertEqual(d[k],v)
            obs=dict(logit_storage=COMPACT_LOGITS,logit_features=d,features={'candidate_token_id':old['candidate_token_id']})
            self.assertEqual(compact_action(obs,triggers),old)
            self.assertEqual(d['candidate_tie_count'],raw.count(max(raw)))
            non=[v for i,v in enumerate(raw) if i not in triggers and np.isfinite(v)]
            self.assertEqual(d['nontrigger_max_tie_count'],non.count(max(non)) if non else 0)

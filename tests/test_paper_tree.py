"""Protocol regressions with deterministic synthetic logits. No GPU or model needed."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from runner import paper_tree as pt
from runner.policy import Actor, cheap_from_observation, cheap_tensor
from treecore.greedy_stage1 import raw_features, precommit_features
from treecore.main_tree import MainTreeDecoder


class Tokenizer:
    def decode(self, ids, **kw):
        return ''.join({0:'Wait',1:'okay',2:'</think>',3:'EOS',4:'prompt'}[t] for t in ids)


class FakeEngine:
    """The last alternative ends branches early. The trunk can have no events."""
    def __init__(self,runtime,profile,out,**kw):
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
            out.append(dict(id=r['id'],trace=trace,events=events,num_cached_tokens=0))
        return out


class PaperTreeTest(unittest.TestCase):
    def test_collection_views_fitting_and_resume(self):
        rows=[dict(question_id=str(i),group_id=str(i),partition='train',reference='1',difficulty_level=1) for i in range(2)]
        runtime=dict(revision='abc')
        profile=dict(hidden_size=40,trigger_ids=[0],close_think_id=2,eos_ids=[3])
        with tempfile.TemporaryDirectory() as td, patch.object(pt,'NaturalEngine',FakeEngine):
            root=Path(td)/'archive'
            kw=dict(model_key='toy',profile=profile,depth=4,encode_prompt=lambda t,q:[4] if q['question_id']=='0' else [1])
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
                expected=[0]*6+[2,3] if leaf['actual_actions']=='A' or r['step']==1 else [0]*r['step']+[1,3]
                self.assertEqual(carrier['token_ids'],expected)
            self.assertEqual(pt.read(root/'0001/result.json')['cost']['roots'],0)
            for fam in ['full_hidden','cheap']:
                out=Path(td)/fam
                result=pt.fit(root,out,depth=1,family=fam,model_key='toy',revision='abc',expected_questions=2)
                self.assertEqual(result['eligible_questions'],1)
                self.assertEqual([m['epoch'] for m in result['models']],[40,160,600])
                score=Actor(out/'e600.pt').predict(np.zeros(40),np.zeros(19))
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

    def test_cheap_pairing_on_empty_support_and_ties(self):
        for raw in ([3.,3.,2.,2.],[4.,3.,-float('inf'),-float('inf')]):
            z=torch.tensor(raw)
            d={'candidate_token_id':0,'candidate_raw_logit':raw[0]}
            diag={**raw_features(z,{0,1},d),**d}
            obs=dict(features=precommit_features(300,16384,0,([1,200],[0,1]),False,diag),logit_features=diag)
            offline=cheap_from_observation(obs,'wait')
            online=cheap_tensor(z[None,:],[0],[0,1],[0],[300],[[(1,0),(200,1)]])[0].numpy()
            np.testing.assert_allclose(offline,online,rtol=1e-6,atol=1e-6)

    def test_pca_matching_heads(self):
        rng=np.random.default_rng(4)
        h=rng.normal(size=(50,40)).astype('float32'); c=rng.normal(size=(50,19)).astype('float32')
        x,p=pt.preprocess(h,c,'PCA32')
        both,p2=pt.preprocess(h,c,'PCA32+Cheap')
        np.testing.assert_array_equal(x,both[:,:32])
        np.testing.assert_array_equal(p['basis'],p2['basis'])
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'candidate.pt'; np.savez(path.parent/'prep.npz',**p2)
            net=torch.nn.Linear(51,1)
            torch.save(dict(method='PaperLinearTree-v0.2',weights=net.state_dict(),family='PCA32+Cheap',
                            dimension=51,prep_sha256=pt.file_sha(path.parent/'prep.npz')),path)
            scores=Actor(path).predict_tensor(torch.from_numpy(h),torch.from_numpy(c))
            torch.testing.assert_close(scores,net(torch.from_numpy(both)).flatten().sigmoid())

    def test_worker_keeps_legal_event_at_eval_boundary_then_honors_natural_close(self):
        from runner.carrier_hook import CarrierControls
        from types import SimpleNamespace as NS
        worker=CarrierControls()
        model=NS(compute_logits=lambda h:h.clone(),lm_head=NS(weight=torch.eye(5)))
        worker.get_model=lambda:model
        with tempfile.TemporaryDirectory() as td:
            spec=dict(offset=9830,closed=False,history=[],folder=td,prompt_length=10,call_key='prefix')
            req=NS(sampling_params=NS(extra_args={'carrier':spec}),num_tokens=4,prompt_token_ids=[4]*4)
            worker.model_runner=NS(input_batch=NS(req_ids=['internal-id']),requests={'internal-id':req},seq_lens=NS(np=[4]))
            worker.install_carriers(td,dict(source=dict(trigger_ids=[0],close_think_id=2,eos_ids=[3]),
                                            formal_main_budget=16384,think_ratio=None))
            for i,token in enumerate([0,0,2,0,3]):
                scores=torch.zeros(1,5);scores[0,token]=3
                req.num_tokens=4+i;worker.model_runner.seq_lens.np=[4+i]
                torch.testing.assert_close(model.compute_logits(scores),scores)
            trace,events=worker.pop_carrier('prefix')
            self.assertEqual([e['step'] for e in events],[9830,9831])
            self.assertEqual([s[4] for s in trace],[False]*5)
            self.assertEqual([s[5] for s in trace],[True,True,False,False,False])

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

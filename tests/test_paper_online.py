"""CPU replay of the pinned author state machines and the actual vLLM eager hook."""
import json
import math
import os
import re
import tempfile
import unittest
from types import SimpleNamespace as N
from unittest.mock import patch

import torch

from runner.cli import ROOT
from runner.paper import GPQA_SUFFIX, paper_author
from runner.paper_online import Session
from runner.paper_rng import ScientificStream
from runner.paper_worker import PaperWorker
from runner.profiles import PAPER_MODELS, paper_config


class Tokens:
    eos_token='[EOS]'
    eos_token_id=302
    pad_token='[EOS]'
    pad_token_id=302
    spec={'</think>':301, '[EOS]':302, 'Wait':303}
    def encode(self,s,**kw):
        return [self.spec[x] if x in self.spec else ord(x) for x in re.findall(r'</think>|\[EOS\]|Wait|.',s,re.S)]
    def decode(self,ids,**kw):
        reverse={v:k for k,v in self.spec.items()}
        return ''.join(reverse.get(i,chr(i)) for i in ids)
    def __call__(self,s,**kw):
        ids=self.encode(s)
        ends=[];at=0
        for i in ids:
            n=len(self.decode([i]))
            ends.append([at,at+n]);at+=n
        return dict(input_ids=ids,offset_mapping=ends)


from runner.paper_fidelity import author_fixture as _author_fixture

def author_fixture(*args,**kwargs): return _author_fixture(*args,tok=Tokens(),**kwargs)


class OnlineTests(unittest.TestCase):
    def test_bare_thinking_eos_resumes_author(self):
        for model in ('qwen3-8b','deepseek-r1-distill-llama-8b'):
            for method in ('DEER','CGRS'):
                with self.subTest(model=model,method=method):
                    result,calls=author_fixture(model,method,'AIME25',bare_eos=True)
                    self.assertEqual(calls[0]['tokens'],Tokens().encode('x[EOS]'))
                    self.assertEqual([c['phase'] for c in calls], ['thinking','answer'])
                    self.assertEqual(result['transition_reason'],'thinking_eos')
                    self.assertEqual(result['termination'],'EOS')
                    for probe,key in [(True,'G_probe'),(False,'G_main')]:
                        self.assertEqual(result[key],sum(len(c['tokens']) for c in calls if bool(c['probe'])==probe))

    def test_unexpected_confidence_exceptions_propagate(self):
        for method,target,error in [('DEER','methods.torch.exp',RuntimeError),
                                    ('CGRS','baseline58.cgrs_complete_v3.checked_certainty',MemoryError)]:
            with self.subTest(method=method),patch(target,side_effect=error('test failure')):
                with self.assertRaisesRegex(RuntimeError,'test failure'):
                    author_fixture('qwen3-8b',method,'AIME25')

    def test_warmed_author_avoids_source_reads_compilation_and_output_directories(self):
        for method in ('DEER','CGRS'):
            from runner.paper_online import Online
            prep=Online.prepare_timing(N(model_key='qwen3-8b'),method,None)
            self.assertTrue(prep['author_precompiled'])
            self.assertEqual(len(prep['author_sha256']),64)
            with patch('pathlib.Path.read_bytes',side_effect=AssertionError('source reread')), \
                 patch('ast.parse',side_effect=AssertionError('author recompiled')), \
                 patch('os.makedirs',side_effect=AssertionError('author output directory')):
                result,_=author_fixture('qwen3-8b',method,'GPQA_D')
            self.assertEqual(result['termination'],'EOS')

    def test_philox_golden_and_seek(self):
        identity=["etcrc-paper-v0.2",2026103005,"qwen3-8b","CGRS","E1","GPQA_D","测/1","cgrs_gate"]
        expected=[.8217682671355601,.6602781270105874,.6727209086822861,.10608799098304234,.01847363265679247]
        for n,value in enumerate(expected):
            stream=ScientificStream(identity,n)
            self.assertEqual(stream.seed,15596117045539455374)
            self.assertEqual(stream.uniform(),value)

    def test_deer_both_author_programs_and_datasets(self):
        for model in ["qwen3-8b","r1-distill-llama-8b"]:
            if model not in PAPER_MODELS: model=next(k for k in PAPER_MODELS if "llama" in k)
            for dataset in ["AIME25","GPQA_D"]:
                with self.subTest(model=model,dataset=dataset):
                    r,calls=author_fixture(model,"DEER",dataset)
                    self.assertEqual(r['termination'],'EOS')
                    self.assertEqual([c['probe'] for c in calls],[0,1,0])
                    self.assertEqual(calls[1]['limit'],20)
                    self.assertEqual(calls[1]['stop']==['</think>'],model.startswith('qwen3'))
                    self.assertEqual(Tokens().decode(calls[1]['ids']).endswith(GPQA_SUFFIX),dataset=='GPQA_D')
                    self.assertEqual([e['value'] for e in r['author_events'] if e['kind']=='deer_confidence'],[1.])
                    self.assertEqual(r['G_main'],sum(len(c['tokens']) for c in calls if not c['probe']))
    def test_deer_requires_last_decoded_entry(self):
        r,c=author_fixture('qwen3-4b','DEER','GPQA_D',marker=False)
        self.assertEqual([e['value'] for e in r['author_events'] if e['kind']=='deer_confidence'],[0.])
        self.assertEqual([x['probe'] for x in c],[0,1,0,0])
        r,_=author_fixture('qwen3-4b','DEER','AIME25',short=True)
        self.assertEqual(r['termination'],'METHOD_CONFIDENCE_FAILURE')

    def test_cgrs_authors_gate_thinking_and_answer(self):
        for model in ['qwen3-8b',next(k for k in PAPER_MODELS if 'llama' in k)]:
            for dataset in ('GPQA_D','AIME25'):
                r,c=author_fixture(model,'CGRS',dataset)
                self.assertEqual(r['termination'],'EOS')
                self.assertEqual([x['probe'] for x in c],[0,5,0,0])
                self.assertEqual([x['gate'] is not None for x in c],[False,False,True,True])
                self.assertEqual(Tokens().decode(c[1]['ids']).endswith(GPQA_SUFFIX),dataset=='GPQA_D')
                self.assertGreater(c[2]['gate'],.99)

if __name__=='__main__': unittest.main()


class DispatchTests(unittest.TestCase):
    def test_real_scheduler_interleaves_two_phase_questions_and_bounds_concurrency(self):
        from runner.paper_online import Online
        import itertools,sys,types
        cfg=json.loads((ROOT/'configs/protocol.json').read_text())
        cfg['source']['eos_ids']=[33]
        class T(Tokens):
            def apply_chat_template(self,msgs,**kw):
                return self.encode(msgs[-1]['content']+'<|im_start|>assistant\n')
        tok=T()
        jobs=[dict(question_id=str(i),question='sum '+str(i),dataset='AIME25') for i in range(7)]
        class Engine:
            def __init__(self):
                self.pending={}
                self.llm_engine=self
                self.peak=0
                self.trace={}
            def add_request(self,rid,prompt,params):
                self.pending[rid]=(prompt['prompt_token_ids'],params)
                self.peak=max(self.peak,len(self.pending))
            def step(self):
                rid=list(self.pending)[-1]
                ids,p=self.pending.pop(rid)
                result=tok.encode('[[4]]!' if p.max_tokens==1024 else 'answer!')
                self.trace[rid]=dict(tokens=result,events=[],rows=[])
                return [N(request_id=rid,prompt_token_ids=ids,outputs=[N(token_ids=result,finish_reason='stop',stop_reason=33)],finished=True)]
            def collective_rpc(self,name,args):return [self.trace.pop(args[0])]
        m=types.ModuleType('vllm');m.SamplingParams=N
        sm=types.ModuleType('vllm.sampling_params');sm.RequestOutputKind=N(FINAL_ONLY=1)
        with patch.dict(sys.modules,{'vllm':m,'vllm.sampling_params':sm}):
            for method in ['TALE-EP','NoThinking','Vanilla']:
                for size in [1,3]:
                    o=object.__new__(Online)
                    o.tok,o.cfg,o.concurrency,o.engine,o.seed,o.model_key,o.counter,o.cgrs_ids=tok,cfg,size,Engine(),2026103005,'qwen3-8b',itertools.count(),[]
                    results=list(o.run(method,jobs,stage='E1',repeat=1))
                    self.assertEqual(o.engine.peak,size)
                    self.assertEqual({q['question_id'] for q in results},{q['question_id'] for q in jobs})
                    for r in results:
                        role=(['estimate'] if method=='TALE-EP' else [])+['main']*(1 if method=='NoThinking' else 2)
                        self.assertEqual([c['role'] for c in r['calls']],role)
                        self.assertEqual(r['G_main'],len(r['output_ids']))
                        if method=='TALE-EP':
                            self.assertEqual(r['estimated_budget'],4)
                            self.assertEqual(r['calls'][1]['parent_call_id'],'c0000')

    def test_scientific_draws_do_not_advance_past_frontend_stop(self):
        tok=Tokens()
        cfg=N(cfg=dict(context=32768),tok=tok,model_key='qwen3-8b',cgrs_ids=[],seed=2026103005)
        specs=[]
        def submit(ids,limit,stops,spec):
            specs.append(spec)
            answer=N(outputs=[N(token_ids=[1,2],stop_reason='STOP',finish_reason='stop')],prompt_token_ids=ids)
            return answer,dict(tokens=[1,2,3],events=[dict(step=i,draw_index=spec['cursor']+i) for i in range(3)],rows=[[(i,-1.)] for i in range(3)])
        s=Session(cfg,dict(question_id='q',dataset='gpqa'),'DEER','E1',1,None,submit)
        s.generate([9],20,['STOP'],1);s.generate([9],20,['STOP'],1)
        self.assertEqual([x['cursor'] for x in specs],[0,2])
        self.assertEqual(s.snapshots['deer_probe']['draws'],4)
        self.assertEqual(s.requests[0]['uncommitted_head_tokens'],[3])
        self.assertEqual(s.snapshots['deer_probe']['identity'][-3],'GPQA_D')

    def test_timed_vanilla_skips_unused_alternative_but_keeps_actions(self):
        cfg=dict(sr18={'Wait':0},source=dict(trigger_ids=[0],close_think_id=3,eos_ids=[4]),formal_main_budget=16384,think_ratio=.6)
        w=PaperWorker();head=N(compute_logits=lambda h:h.clone());w.get_model=lambda:head;w.install_paper(cfg)
        req={k:N(num_tokens=1,prompt_token_ids=[8],sampling_params=N(extra_args={'paper':dict(
            mode='Vanilla',call_key=k,timing_vanilla=(k=='time'))})) for k in ('e1','time')}
        w.model_runner=N(input_batch=N(req_ids=list(req)),requests=req,seq_lens=N(np=[1,1]))
        self.assertEqual(head.compute_logits(torch.tensor([[3.,2.,1.,0.,0.]]*2)).argmax(-1).tolist(),[0,0])
        a=w.take_paper_trace('e1')['events'][0];b=w.take_paper_trace('time')['events'][0]
        self.assertEqual((a['alternative_id'],a['alternative_measured']),(1,True))
        self.assertEqual((b['alternative_id'],b['alternative_measured']),(None,False))
        self.assertEqual([a[k] for k in ('candidate','actual_action','committed_id','fallback')],
                         [b[k] for k in ('candidate','actual_action','committed_id','fallback')])

    def test_mixed_policy_requests_and_empty_support(self):
        from runner.paper_worker import PaperWorker
        keys=['h','c','as','v','rand']
        cfg=dict(sr18={'Wait':0,'But':1},source=dict(trigger_ids=[0,1],close_think_id=4,eos_ids=[5]),formal_main_budget=16384,think_ratio=.6)
        w=PaperWorker();head=N(compute_logits=lambda x:x.clone());w.get_model=lambda:head
        w.install_paper(cfg)
        def pred(p):
            actor=N(family='FullHidden')
            actor.predict_tensor=lambda h,c:torch.full((len(h),),p)
            return actor
        w.paper_actors={'h':pred(.5),'c':pred(.51)}
        streams=['etcrc-paper-v0.2',2026103005,'toy','RandomSuppress-0.5','E2','MATH500','q','random_action']
        req={}
        for k,mode in zip(keys,['ETCRC','ETCRC','AlwaysSuppress','Vanilla','RandomSuppress']):
            spec=dict(mode=mode,call_key=k,checkpoint=k)
            if k=='rand':spec.update(identity=streams,cursor=0)
            req[k]=N(num_tokens=1,prompt_token_ids=[9],sampling_params=N(extra_args=dict(paper=spec)))
        w.model_runner=N(input_batch=N(req_ids=keys),requests=req,seq_lens=N(np=[1]*5))
        raw=torch.tensor([[1.,0.,0.,0.,0.,0.]]*5)
        raw[2,2:]=-torch.inf
        for invalid in (torch.nan,torch.inf):
            bad=raw.clone();bad[0,1]=invalid
            with self.assertRaisesRegex(ValueError,'Invalid raw logits'):
                head.compute_logits(bad)
        self.assertEqual(w.paper_traces,{})
        chosen=head.compute_logits(raw).argmax(-1).tolist()
        self.assertEqual(chosen[:4],[0,2,0,0])
        w.model_runner.input_batch.req_ids=list(reversed(keys))
        w.model_runner.seq_lens.np=[2]*5
        for r in req.values():r.num_tokens+=1
        head.compute_logits(raw.flip(0))
        for k in keys:
            e=w.take_paper_trace(k)['events']
            self.assertEqual([x['step'] for x in e],[0,1])
            if k=='as': self.assertTrue(all(x['fallback'] for x in e))

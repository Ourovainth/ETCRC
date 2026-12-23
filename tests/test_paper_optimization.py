"""CPU regression coverage for the common budget and the difficulty-stratified panels."""
from collections import Counter
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as N
import unittest
from unittest.mock import patch

from runner.paper_panels import check_splits, stem_key
from runner.paper_store import contract, csv_rows, digest
from runner.paper_transition import check_contract, handoff, SEPARATOR, solve, stops
from runner.paper_reports import _diagnostics, _rates
from runner.paper_tree import NaturalEngine
from runner.paper_online import Online, prompt_settings
from runner.profiles import PAPER_MODELS, paper_config
from test_paper_online import Tokens

X, CLOSE, EOS = ord('x'), 301, 302
PROMPT = [ord('P')]
SOURCE = dict(trigger_ids=[303], close_think_id=CLOSE, eos_ids=[EOS, 304])
CFG = dict(formal_main_budget=16384, think_ratio=.6, source=SOURCE, context=32768)


class ProtocolTests(unittest.TestCase):
    def test_contract_and_routing(self):
        for key, meta in PAPER_MODELS.items():
            rt = dict(revision=meta['revision'])
            train = paper_config(rt, key, 'collect_ratio06_b16384')
            online = paper_config(rt, key)
            for k in ('formal_main_budget','context','source','think_ratio','force_think_close','prompt_system'):
                self.assertEqual(train[k],online[k])
        rows = [r for r in csv_rows('AUXILIARY_MATRIX.csv') if r['task_kind']=='collect']
        self.assertEqual({r['model_key'] for r in rows},set(PAPER_MODELS))
        self.assertTrue(all(r['stage_profile']=='collect_ratio06_b16384' for r in rows))
        for key, value in (('thinking_eos','stop'), ('deer_quota_buffer',50), ('separator','</think>')):
            spec=contract()
            spec['transition'][key]=value
            with self.assertRaises(ValueError):
                check_contract(spec)
        spec=contract()
        spec['profiles']['collect_ratio06_b16384']['think_ratio']=None
        with self.assertRaises(ValueError):
            check_contract(spec)

    def test_label_counts_ids_and_stems(self):
        panels = dict(contract()['panels'])
        rows = []
        for part, nums in [('train',[50,50,100,125,175]), ('validation',[10,10,20,25,35])]:
            self.assertEqual(panels['sampling'][part],nums)
            subset = []
            for level, n in enumerate(nums,1):
                for i in range(n):
                    q = f'{part} {level} minus {i}'
                    subset.append(dict(partition=part, question_id=q, question=q, group_id=stem_key(q),
                                       difficulty_level=level))
            panels[part+'_ids_sha256']=digest([q['question_id'] for q in subset])
            panels[part+'_rows_sha256']=digest(subset)
            rows.extend(subset)
        check_splits(rows, [], panels)
        for dup in (dict(question_id='test',question='  $TRAIN 1 minus 0.?$'),
                    dict(question_id=rows[-1]['question_id'],question='entirely different')):
            with self.assertRaises(ValueError):
                check_splits(rows,[dup],panels)
        self.assertEqual(stem_key(r'$\dfrac{1}{2}$'),stem_key(r'\frac {1}{2}.'))

    def test_bare_eos_close_and_full_quota(self):
        tok=Tokens()
        for ids, why in [([EOS],'thinking_eos'), ([X,304],'thinking_eos'), ([X,CLOSE],'natural'),
                         ([X]*9829+[CLOSE],'natural'), ([X]*9830,'budget')]:
            calls=[]
            def generate(prompt, limit, *, phase):
                calls.append((phase,limit,prompt))
                return None, ids if phase=='thinking' else [303,EOS], {}
            ans=solve(N(tok=tok,cfg=CFG,generate=generate),PROMPT)
            self.assertEqual(ans['transition_reason'],why)
            self.assertEqual(ans['forced_close'],why=='budget')
            self.assertEqual(ans['G_main'],len(ids)+2)
            self.assertEqual(calls[0],('thinking',9830,PROMPT))
            self.assertEqual(calls[1][:2],('answer',16384-len(ids)))
            self.assertEqual(tok.decode(calls[1][2]).count('</think>'),1)
            self.assertTrue(tok.decode(calls[1][2]).endswith(SEPARATOR))
            self.assertTrue(ans['text'].endswith(SEPARATOR+'Wait[EOS]'))
        self.assertEqual(stops(CFG,'thinking'),[EOS,304,CLOSE])
        for phase in ('answer','estimate','probe'):
            self.assertEqual(stops(CFG,phase),[EOS,304])
        with self.assertRaises(ValueError):
            handoff(tok,CFG,PROMPT,[X]*9831)
        for last in (EOS,CLOSE):
            _,tail,_=handoff(tok,CFG,PROMPT,tok.encode('x\n\n')+[last])
            self.assertEqual(tail,'x'+SEPARATOR)

    def test_inherited_prefix_uses_original_budget_even_at_final_step(self):
        def generate(prompt, limit, *, phase):
            self.assertEqual(limit, 1 if phase=='thinking' else 6554)
            return None, [X]*limit, {}
        ans=solve(N(tok=Tokens(),cfg=CFG,generate=generate),PROMPT,[X]*9829)
        self.assertEqual((ans['G_main'],ans['thinking_tokens'],ans['answer_tokens']),(6555,9830,6554))
        self.assertEqual(ans['termination'],'MAX_NEW_TOKENS')
        self.assertTrue(ans['forced_close'])


class PaperCalls(unittest.TestCase):
    def setUp(self):
        key='qwen3-8b'
        cfg=paper_config(dict(revision=PAPER_MODELS[key]['revision']),key)
        self.o=Online.__new__(Online)
        self.o.cfg=dict(cfg,source=SOURCE)
        self.o.tok=Tokens()
        self.o.seed,self.o.model_key,self.o.cgrs_ids=2026103005,key,cfg['cgrs_ids']
        self.q=dict(question_id='one',dataset='math',question='Test')
        self.prompt=self.o.tok.encode('Question<think>\n')

    def run_script(self,method,replies):
        def submit(ids, limit, stops, spec):
            tokens=replies[spec['phase']]
            width=spec['probe']
            rows=[[(i,-.01)]+[(j,-30.) for j in range(1,width)] for i in tokens] if width else []
            answer=N(prompt_token_ids=ids, outputs=[N(token_ids=tokens,stop_reason=None,finish_reason='stop')])
            return answer,dict(tokens=tokens,events=[],rows=rows)
        with patch('runner.paper_online.encode',return_value=self.prompt):
            return self.o._question(self.q,method,'E1',1,None,submit,0)

    def test_full_budget_and_common_start_including_authors(self):
        expected=self.prompt+self.o.tok.encode('x'*9830+SEPARATOR)
        for method in ('Vanilla','ETCRC','AlwaysSuppress','RandomSuppress-0.5','DEER','CGRS'):
            with self.subTest(method=method):
                r=self.run_script(method,dict(thinking=[X]*9830,answer=[X]*6554,probe=[X, EOS if method=='CGRS' else CLOSE]))
                main=[c for c in r['calls'] if c['role']=='main']
                self.assertEqual([c['prompt_ids'] for c in main],[self.prompt,expected])
                self.assertEqual([c['limit'] for c in main],[9830,6554])
                self.assertEqual((r['G_main'],r['termination']),(16384,'MAX_NEW_TOKENS'))
                self.assertEqual(r['G_probe'],2 if method in ('DEER','CGRS') else 0)
                self.assertEqual(r['transition_reason'],'budget')

    def test_both_eos_ids_across_methods(self):
        for endpoint in (EOS,304,CLOSE):
            for method in ('Vanilla','ETCRC','DEER','CGRS'):
                r=self.run_script(method,dict(thinking=[X,endpoint],answer=[X,EOS]))
                self.assertEqual(r['G_main'],4)
                self.assertEqual(r['G_probe'],0)
                self.assertEqual(r['calls'][1]['prompt_ids'],self.prompt+self.o.tok.encode('x'+SEPARATOR))
                self.assertEqual(r['calls'][1]['limit'],16382)

    def test_estimator_limit_fallback_and_diagnostics(self):
        self.assertEqual(prompt_settings()['TALE']['estimate_max_tokens'],1024)
        counts=Counter(questions=3,estimate_calls=3)
        for ids,budget,hit in [([X]*1024,-1,True),([X,EOS],-1,False),
                              (self.o.tok.encode('[[0]]')+[EOS],0,False)]:
            with patch.object(self.o.tok,'apply_chat_template',return_value=PROMPT,create=True), \
                 patch('runner.prompt_baselines.encode',return_value=self.prompt):
                row=self.run_script('TALE-EP',dict(estimate=ids,thinking=[CLOSE],answer=[EOS]))
            self.assertEqual(row['G_estimate'],len(ids))
            self.assertEqual(row['estimated_budget'],budget)
            self.assertEqual(row['estimate_hit_limit'],hit)
            self.assertEqual(row['G_main'],2)
            _diagnostics(counts,row)
        self.assertEqual(_rates(counts),dict(estimate_parse_success_rate=1/3,
                        estimate_parse_failure_rate=2/3,estimate_limit_hit_rate=1/3))


class CollectionPhases(unittest.TestCase):
    def test_batch_reentry_after_natural_quota_and_last_s_token(self):
        # Exercise real collector dispatch with interleaved physical request IDs.
        calls={}
        traces={}
        live={}
        def add(rid, prompt, params):
            self.assertNotIn(rid,calls)
            self.assertEqual(params.extra_args['carrier']['call_key'],rid)
            calls[rid]=live[rid]=(prompt['prompt_token_ids'],params)
        def step():
            answers=[]
            for rid,(ids,params) in list(live.items())[::-1]:
                del live[rid]
                spec=params.extra_args['carrier']
                if rid.endswith(':answer'):
                    self.assertTrue(spec['closed'])
                    self.assertFalse(spec['capture'])
                    self.assertEqual(params.stop_token_ids,[EOS,304])
                    # Even a trigger token in the final answer is not an event.
                    reply=[303,EOS]
                else:
                    self.assertEqual(params.stop_token_ids,[EOS,304,CLOSE])
                    reply=([X,CLOSE] if rid.startswith('trunk:') else [X])
                traces[rid]=([(i,None,i,None,False,False) for i in reply],[])
                answers.append(N(request_id=rid,prompt_token_ids=ids,num_cached_tokens=1,finished=True,
                                 outputs=[N(token_ids=reply)]))
            return answers

        engine=object.__new__(NaturalEngine)
        engine.tokenizer,engine.cfg,engine.active,engine.ready=Tokens(),CFG,{},[]
        engine.engine=N(llm_engine=N(add_request=add,step=step),
                        collective_rpc=lambda name,args:[traces.pop(args[0])])
        modules={'vllm':N(SamplingParams=N),'vllm.sampling_params':N(RequestOutputKind=N(FINAL_ONLY=1))}
        with tempfile.TemporaryDirectory() as td,patch.dict(sys.modules,modules):
            engine.root=Path(td)
            cases=[('trunk',[],2,'natural'),('s:eos',[X,304],2,'thinking_eos'),
                   ('s:close',[CLOSE],1,'natural'),('s:quota',[X]*9830,9830,'budget'),
                   ('s:near',[X]*9829,9830,'budget')]
            requests=[dict(id=k,prompt_token_ids=PROMPT,prefix_ids=prefix,folder=td) for k,prefix,_,_ in cases]
            results=engine.run_batch(requests)
            for (key,prefix,n,why),r in zip(cases,results,strict=True):
                ids,params=calls[key+':answer']
                self.assertEqual(params.max_tokens,16384-n)
                self.assertEqual(params.extra_args['carrier']['offset'],n)
                self.assertTrue(engine.tokenizer.decode(ids).endswith(SEPARATOR))
                self.assertEqual(r['transition']['transition_reason'],why)
                self.assertEqual(r['transition']['thinking_tokens'],n)
                self.assertEqual(r['transition']['answer_tokens'],2)
                self.assertEqual(r['gpu_sampled_tokens'],n+2-len(prefix))
                self.assertEqual(r['prefill_requests'],1+int(n!=len(prefix)))
                self.assertEqual(r['num_cached_tokens'],r['prefill_requests'])
                self.assertEqual(r['events'],[])
                self.assertEqual(len(r['token_ids']),len(r['trace']))
            self.assertEqual(calls['s:near:thinking'][1].max_tokens,1)
            self.assertFalse(engine.active or live or traces)


if __name__=='__main__':
    unittest.main()

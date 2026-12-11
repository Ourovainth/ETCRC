"""Fixed ETCRC-matched method dispatch; models only supplied by resident owner."""
from functools import lru_cache
import ast,contextlib,copy,io,json,math,os,sys,time
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
from typing import List,Dict,Any
import numpy as np
import torch
from baseline58.cgrs_complete_v3 import (InjectedHFGenerate,AuthorHFHarness,ObserveAuthorQuota,Params,NullProgress,JobStop,totals,decode,INDUCER)
from baseline58.cgrs_cpu import OuterWrapper


class DeerOuter(OuterWrapper):
    def visit_Assign(self,node):
        if any(isinstance(t,ast.Name) and t.id=='args' for t in node.targets):node.value=ast.Name(id='_args',ctx=ast.Load())
        if any(isinstance(t,ast.Attribute) and t.attr=='model_context_len' for t in node.targets):node.value=ast.Constant(32768)
        return super().visit_Assign(node)

class DeerHarness(AuthorHFHarness):
    @staticmethod
    @lru_cache(maxsize=8)
    def compiled(source):
        tree=ast.parse(source);names={'main','calculate_average_max_prob_from_logprobs','seq_rep_n'}
        nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
        outer=DeerOuter();module=ast.fix_missing_locations(ObserveAuthorQuota().visit(outer.visit(ast.Module(body=nodes,type_ignores=[]))))
        return compile(module,'DEER-author-main-matched','exec')

    def run(self,source,output_dir):
        code=self.compiled(source)
        args=SimpleNamespace(model_name_or_path=self.backend.settings['model'].split('/')[-1],dtype='bfloat16',max_len=16384,model_context_len=32768,
            gpu_memory_utilization=.9,trust_remote_code=False,dataset=getattr(self.backend,'dataset','math'),dataset_dir='SEALED',output_path=str(output_dir),run_time=1,
            no_thinking=0,rep=0,points=1,af=0,max_judge_steps=10,policy=getattr(self.backend,'deer_policy','avg1'),threshold=self.backend.settings["evaluation"]["DEER_threshold"],think_ratio=self.backend.settings["think_ratio"],batch_size=1,temperature=0.,top_p=1.,prob_check_max_tokens=20)
        ns=dict(torch=torch,np=np,math=math,os=getattr(self.backend,"author_os",os),sys=sys,time=time,List=List,Dict=Dict,Any=Any,
            Counter=Counter,LLM=lambda **kw:self,SamplingParams=Params,AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a,**k:self.tok),
            tqdm=NullProgress,read_jsonl=lambda p:self.question_rows(),write_jsonl=lambda values,p:self.outputs.extend(copy.deepcopy(values)),
            _matched_prompt=self.matched_prompt,_iteration_guard=self.guard,_observe_quota=self.observe_quota,_observe_terminal=self.observe_terminal,
            _args=args,ngrams=lambda tokens,n:zip(*(tokens[i:] for i in range(n))))
        exec(code,ns)
        original=ns['calculate_average_max_prob_from_logprobs']
        def confidence(rows,policy='avg1'):
            try:
                result=float(original(rows,policy))
                if not math.isfinite(result):raise ValueError('DEER_NONFINITE_CONFIDENCE')
                self.backend.journal.add('deer_confidence',value=result,policy=policy,row_widths=[len(x) for x in rows],skip_first=True,exp_dtype='float32')
                return result
            except Exception as exc:
                self.backend.journal.add('certainty_failure',error=str(exc),error_type=type(exc).__name__,undefined_mean=bool(rows) and not any(rows[1:]));raise
        ns['calculate_average_max_prob_from_logprobs']=confidence
        out=io.StringIO();failure=None
        try:
            ns['print'] = lambda *a, **k: print(*a, file=out, **k)
            ns['main']()
        except BaseException as exc:failure=dict(type=type(exc).__name__,message=str(exc))
        return dict(native_outputs=self.outputs,native_terminal_states=self.terminal_states,stdout=out.getvalue(),failure=failure,**self.backend.snapshot())


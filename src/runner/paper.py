import json,sqlite3,sys,os,time,traceback
from pathlib import Path
from types import SimpleNamespace

import torch
from runner.hook import ROOT,CFG,SR,rpc_snapshot
from methods import DeerHarness
from .paper_transition import SEPARATOR, handoff, thinking_limit, termination
from baseline58.cgrs_complete_v3 import AuthorHFHarness,MainAccount,Journal,JobStop,decode
from baseline58.cgrs_v3_components import classify_path
from baseline58.v2.sampling import Stream
VENDOR=ROOT/'vendor'
def save(p,data):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False));tmp.replace(p)

class Session:
    def __init__(self,engine,tok,method,qid):
        self.engine,self.tok,self.method,self.qid=engine,tok,method,qid
        self.families={str(i):tok.decode([i]).strip().lower() for i in SR}
        dataset='CGRS_MATCHED_HF_V1' if method=='CGRS' else method+'_MATCHED_CAMPAIGN_V1'
        self.streams={s:rpc_snapshot(Stream(2026110401,dataset,qid,method,s)) for s in ['gate','probe']} if method in ['DEER','CGRS'] else {}
        self.requests=[]
    def generate(self,ids,limit,stop=(),probe=0,gate=None):
        from vllm import SamplingParams
        assert limit>0 and len(ids)+limit<=32768
        self.engine.collective_rpc('amc_begin',args=(self.method,self.qid,probe,gate,self.streams,self.families))
        try:
            sp=SamplingParams(temperature=0.,top_p=1.,max_tokens=limit,stop=list(stop) or None,
                skip_special_tokens=False,spaces_between_special_tokens=False,stop_token_ids=CFG['source']['eos_ids'])
            ans=self.engine.generate([dict(prompt_token_ids=ids)],sp,use_tqdm=False)[0]
            assert list(ans.prompt_token_ids)==ids
            out=ans.outputs[0]
        finally:
            info=self.engine.collective_rpc('amc_end')[0]
        tokens=list(out.token_ids)
        extra=len(info['tokens'])-len(tokens)
        string_stop=isinstance(out.stop_reason,str) and out.stop_reason in stop
        if extra==1 and string_stop and tokens and info['tokens'][:-1]==tokens:
            # V1 can dispatch a further step before the frontend aborts on a stop string.
            # Replay only the RNG draws for committed tokens from the request start.
            for name,start_state in self.streams.items():
                draws_per_step=int((name=='probe' and probe>0) or (name=='gate' and gate is not None and not probe))
                assert info['snapshots'][name]['draws']==start_state['draws']+draws_per_step*(len(tokens)+1)
                if draws_per_step:
                    stream=Stream(*start_state['identity'][1:])
                    stream.restore(start_state)
                    for _ in tokens:stream.uniform()
                    info['snapshots'][name]=rpc_snapshot(stream)
            info['rows']=info['rows'][:len(tokens)]
        elif not tokens or tokens!=info['tokens']:
            matched=next((i for i,(a,b) in enumerate(zip(tokens,info['tokens'])) if a!=b),min(len(tokens),len(info['tokens'])))
            raise ValueError(f"GPU token alignment: committed={len(tokens)}, head={len(info['tokens'])}, common={matched}, commit_tail={tokens[-5:]}, head_tail={info['tokens'][-5:]}, stop={out.stop_reason}, probe={probe}, gate={gate}")
        self.streams=info['snapshots']
        self.requests.append(dict(input_length=len(ids),limit=limit,stop=list(stop),probe=probe,gate=gate,
            ids=tokens,uncommitted_head_tokens=info['tokens'][len(tokens):],finish=out.finish_reason,stop_reason=out.stop_reason,events=info['events'],probe_logprobs=info['rows']))
        return out,tokens,info

GPQA_SUFFIX = '\n**Final Answer**\nI believe the final answer, rather than the option, is \\boxed'

class PaperBackend:
    is_stub=False
    settings=CFG
    def __init__(self,session,dataset):
        from baseline58.cgrs_cpu import INDUCER
        self.probe_suffix=GPQA_SUFFIX if dataset=='gpqa' else INDUCER
        self.settings=getattr(session,'cfg',CFG);self.dataset=dataset;self.s=session;self.tok=session.tok;self.journal=Journal();self.accounts={};self.stopped={}
    def register(self,qid,prompt,prompt_ids):
        assert self.tok.encode(prompt,add_special_tokens=False)==prompt_ids
        self.accounts[qid]=MainAccount(self.tok,prompt,self.journal,qid,16384)
    def snapshot(self):
        return {'cost':dict(forward_attempts=sum(len(r['ids']) for r in self.s.requests))}
    def bind(self,probability,ids,qid):
        from baseline58.cgrs_cpu import IDS
        assert set(ids)==set(getattr(self.s,'cgrs_ids',IDS)) and 0<=probability<=1
        return float(probability)
    def one(self,qid,prompt,params,stream):
        from baseline58.cgrs_complete_v3 import INDUCER
        a=self.accounts[qid];probe=stream=='probe'
        if qid in self.stopped:raise JobStop(self.stopped[qid])
        if a.generated>=16384:raise JobStop('MAX_NEW_TOKENS')
        paper = getattr(self, 'paper_method', None)
        answer = not probe and params.stop == [self.tok.eos_token]
        phase = 'probe' if probe else 'answer' if answer else 'thinking'
        matched_ids = None
        if paper and answer:
            if not prompt.startswith(a.initial) or not prompt.endswith(SEPARATOR) or hasattr(self, 'transition'):
                raise ValueError('Invalid author answer handoff')
            history = prompt[len(a.initial):-len(SEPARATOR)]
            matched_ids, tail, self.transition = handoff(
                self.tok, self.settings, self.base_prompt, self.thought,
                history=history, early_exit=paper == 'DEER')
            prompt = a.initial + tail
        if probe:
            assert prompt.endswith(self.probe_suffix) and params.temperature==1 and params.top_p==1 and params.max_tokens<=20
            a.reconcile(prompt[:-len(self.probe_suffix)])
        else:
            assert params.temperature==0 and params.top_p==1
            a.reconcile(prompt)
        gates=getattr(params,'logits_processors',None) or []
        assert len(gates)<=1 and getattr(params,'repetition_penalty',1)==1
        ids=self.tok.encode(prompt,add_special_tokens=False)
        limit=params.max_tokens if probe else min(params.max_tokens,16384-a.generated)
        if paper and not probe:
            allowed = (self.settings['formal_main_budget'] if answer else thinking_limit(self.settings)) - a.generated
            if limit != allowed or a.generated != len(self.thought):
                raise ValueError('Author and shared generated-token ledgers disagree')
            if answer:
                ids = matched_ids
            elif not self.thought and ids != self.base_prompt:
                raise ValueError('Author initial prompt drift')
        out,tokens,info=self.s.generate(ids,limit,params.stop or [],params.logprobs if probe else 0,
                                        gates[0] if gates else None, **({'phase':phase} if paper else {}))
        if paper and not probe:
            if answer:
                self.answer_termination = termination(self.settings,tokens,limit)
                self.transition['answer_tokens'] = len(tokens)
            else:
                self.thought.extend(tokens)
        full=decode(self.tok,tokens);hits=[(full.index(x),i,x) for i,x in enumerate(params.stop or []) if x and x in full]
        marker=None;visible=full;reason='REQUEST_MAX_TOKENS'
        if tokens[-1] in self.settings['source']['eos_ids']:
            marker=decode(self.tok,tokens[-1:]);visible=full.removesuffix(marker);reason='EOS'
        elif hits:
            at,_,marker=min(hits);visible=full[:at];reason='INTERNAL_STOP_STRING'
        elif len(tokens)!=limit:raise ValueError('Unexplained internal stop')
        if not probe:
            a.require(len(tokens));a.generated+=len(tokens);a.response(prompt,tokens,visible,full,marker)
            if reason=='EOS' and (not getattr(self,'author_eos',False) or params.stop==[self.tok.eos_token]):self.stopped[qid]='EOS'
        rid=len(self.s.requests)
        for k in range(len(tokens)):self.journal.events.append(dict(kind='generated',stream=stream,request_id=rid,generated_index=k))
        rows=[{i:SimpleNamespace(logprob=v,decoded_token=self.tok.decode([i],skip_special_tokens=False,clean_up_tokenization_spaces=False)) for i,v in row} for row in info['rows']]
        return SimpleNamespace(outputs=[SimpleNamespace(text=visible,token_ids=tokens,logprobs=rows if probe else None,finish_reason=reason,stop_reason=marker)])

def evaluate(engine,tok,m,q,folder):
    s=Session(engine,tok,m,q['qid']);start=time.monotonic()
    try:
        if m in ('NoThinking','TALE'):
            from .prompt_baselines import generate_prompt_baseline
            settings=json.loads((ROOT/'configs/prompt_baselines.json').read_text())[m]
            result=generate_prompt_baseline(s,tok,CFG,m,q,settings)
            return dict(**result, qid=q['qid'],method=m,G_probe=0,seconds=time.monotonic()-start,
                        forced_close=any(e.get('forced_close') for r in s.requests for e in r['events']))
        if m in ['DEER','CGRS']:
            b=PaperBackend(s,q["dataset"]);deer=m=='DEER'
            harness=(DeerHarness if deer else AuthorHFHarness)(tok,[{'id':q['qid'],'prompt_ids':q['prompt']}],b)
            source=VENDOR/('upstream/DEER/vllm-deer.py' if deer else 'upstream_patched/cgrs/crgs.py')
            code=source.read_text()
            if q['dataset']=='gpqa':
                branch="if 'gpqa' in args.dataset:"
                assert code.count(branch)==1
                code=code.replace(branch,'if True:  # GPQA dataset selected')
            run=harness.run(code,folder)
            acc=b.accounts[q['qid']]
            failure=run.get('failure')
            if failure and failure['message'] not in ['EOS','MAX_NEW_TOKENS']:raise RuntimeError(failure)
            if any(e['kind']=='certainty_failure' for e in b.journal.events):
                save(folder/'confidence_errors.json',[e for e in b.journal.events if e['kind']=='certainty_failure'])
            term=classify_path(b,run,q['qid'],dict(G_main=acc.generated))
            if term=='FAILED' and deer and any(e['kind']=='certainty_failure' and e.get('error')=='float division by zero' for e in b.journal.events):
                term='METHOD_CONFIDENCE_FAILURE'
            if term not in ['EOS','MAX_NEW_TOKENS','METHOD_TOO_LONG','METHOD_ANSWER_LENGTH_LIMIT','METHOD_CONTEXT_LIMIT','METHOD_CONFIDENCE_FAILURE']:raise RuntimeError(term)
            text=acc.text[len(acc.initial):];main=acc.generated
        else:
            out,ids,info=s.generate(q['prompt'],16384)
            term='EOS' if ids[-1] in CFG['source']['eos_ids'] else 'MAX_NEW_TOKENS'
            assert term=='EOS' or len(ids)==16384
            text=decode(tok,ids);main=len(ids)
        return dict(forced_close=any(e.get('forced_close') for request in s.requests for e in request['events']),qid=q['qid'],method=m,text=text,G_main=main,G_probe=sum(len(r['ids']) for r in s.requests if r['probe']),
                    uncommitted_head_steps=sum(len(r['uncommitted_head_tokens']) for r in s.requests),termination=term,seconds=time.monotonic()-start)
    finally:
        save(folder/'requests.json',s.requests)



from functools import lru_cache

@lru_cache(maxsize=3)
def author_source(path):
    import hashlib
    data=path.read_bytes()
    return data.decode(),hashlib.sha256(data).hexdigest()

@lru_cache(maxsize=3)
def _matched_author(code, method):
    """Adapt only the shared spending/stop rules in the pinned upstream main.

    Keep retokenized history available to the original quota observer. Chunk
    budgets and exit checks instead consume committed main IDs, including stops.
    Reject a changed upstream program instead of silently missing an override.
    """
    count = "state.get('_charged_thinking', 0)"
    replacements = [
        ('think_limit_tokens - current_generated_thinking_tokens', 'think_limit_tokens - '+count, 3),
        ('total_tokens_before_answer_prompt = current_generated_thinking_tokens',
         'total_tokens_before_answer_prompt = '+count, 1),
        ('current_generated_thinking_tokens >= think_limit_tokens'+(' - 50' if method=='DEER' else ''),
         count+' >= think_limit_tokens', 1),
        ('last_token_id = generated_ids[-1]',
         "last_token_id = generated_ids[-1]\n                if step_type == 'think':\n"
         "                    state['_charged_thinking'] = "+count+" + len(generated_ids)", 1),
        ('last_token_id in last_token_ids:', "last_token_id in last_token_ids or completion_output.finish_reason == 'EOS':", 1),
    ]
    for original, matched, occurrences in replacements:
        if code.count(original) != occurrences:
            raise ValueError(f'Unexpected {method} source for shared budget: {original}')
        code = code.replace(original, matched)
    return code


def author_program(model_key,method):
    if method=='CGRS':
        path=VENDOR/'upstream_patched/cgrs/crgs.py'
        harness=AuthorHFHarness
    elif method=='DEER':
        path=VENDOR/'upstream/DEER'/('vllm-deer-qwen3.py' if model_key.startswith('qwen3-') else 'vllm-deer.py')
        harness=DeerHarness
    else:raise ValueError(method)
    code,digest=author_source(path)
    return harness,path,_matched_author(code,method),digest


def prepare_author(model_key,method):
    harness,path,code,digest=author_program(model_key,method)
    harness.compiled(code)
    return dict(author_source=str(path.relative_to(ROOT)),author_sha256=digest,author_precompiled=True)


def paper_author(session, model_key, method, question, workdir):
    """Execute a pinned author's main with the shared vLLM session injected."""
    qid, prompt = question['question_id'], question['prompt']
    dataset = 'gpqa' if question['dataset'].lower().startswith('gpqa') else 'math'
    backend = PaperBackend(session,dataset)
    backend.deer_policy = 'avg2'
    backend.author_eos = True
    # Author output rows are captured by write_jsonl in memory.
    backend.author_os = SimpleNamespace(path=os.path,makedirs=lambda *args,**kwargs: None)
    harness,source,code,digest=author_program(model_key,method)
    # The outer AST wrapper suppresses the upstream extra initial instruction.
    backend.paper_method, backend.base_prompt, backend.thought = method, list(prompt), []
    run = harness(session.tok,[{'id':qid,'prompt_ids':prompt}],backend).run(code,workdir)
    acc=backend.accounts[qid]
    events=backend.journal.events
    confidence_errors=set()
    for e in events:
        if e['kind']!='certainty_failure':continue
        known=((e.get('error_type'),e['error'])==('ValueError','DEER_NONFINITE_CONFIDENCE') or
               (e.get('error_type'),e['error'],e.get('undefined_mean'))==('ZeroDivisionError','float division by zero',True) or
               e['error']=='ContractError' and e.get('message') in ('AUTHOR_ENTROPY_FIRST_ROW_WIDTH_LE_1','NONFINITE_AUTHOR_CERTAINTY'))
        if not known:raise RuntimeError(f'Unexpected author confidence error {e}')
        confidence_errors.add((e.get('error_type',e['error']),e.get('message',e['error'])))
    failure=run.get('failure')
    if failure and failure['message'] not in ('EOS','MAX_NEW_TOKENS') and (failure['type'],failure['message']) not in confidence_errors:
        raise RuntimeError(failure)
    term='METHOD_CONFIDENCE_FAILURE' if confidence_errors else classify_path(backend,run,qid,dict(G_main=acc.generated))
    if term not in ('EOS','MAX_NEW_TOKENS','METHOD_CONFIDENCE_FAILURE','METHOD_TOO_LONG','METHOD_ANSWER_LENGTH_LIMIT','METHOD_CONTEXT_LIMIT'):
        raise RuntimeError(f'Unclassified author termination {term}: {failure}, {run["native_terminal_states"]}')
    if term in ('EOS','MAX_NEW_TOKENS') and term != getattr(backend, 'answer_termination', None):
        raise ValueError('Missing or inconsistent author answer phase')
    trace=[{k:v for k,v in e.items() if k!='history_text'} for e in events if e['kind'] in
           ('author_thinking_quota','certainty','deer_confidence','certainty_failure')]
    return dict(text=acc.text[len(acc.initial):],termination=term,G_main=acc.generated,G_estimate=0,
                G_probe=sum(len(r['ids']) for r in session.requests if r['probe']),
                method_input_ids=prompt,author_events=trace,author_terminal=run['native_terminal_states'],
                author_log=run['stdout'],source=str(source.relative_to(ROOT)),source_sha256=digest,
                I_main=acc.injected,probe_suffix=backend.probe_suffix,**getattr(backend,"transition",{}))

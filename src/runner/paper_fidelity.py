"""CPU acceptance evidence using the actual pinned tokenizer and executable author main."""
from pathlib import Path
from types import SimpleNamespace as N
import ast
import hashlib
import importlib.metadata
import json
import math
import platform
import tempfile
import torch
from .cli import ROOT,check_model,encode
from .paper import GPQA_SUFFIX,paper_author
from .paper_repeats import N_REPEATS, SEEDS
from .paper_online import Session, prompt_settings
from .paper_transition import SEPARATOR, solve
from .profiles import PAPER_MODELS,paper_config

def author_fixture(model,method,dataset,*,probe_score=1.,marker=True,low_loops=0,short=False,near=False,bare_eos=False,tok=None):
    if tok is None: raise ValueError('Supply a tokenizer')
    encode_ids=lambda text: tok.encode(text,add_special_tokens=False)
    cfg=paper_config(dict(revision=PAPER_MODELS[model]["revision"]),model)
    cfg['source']['eos_ids']=[tok.eos_token_id]
    cfg['source']['close_think_id']=encode_ids('</think>')[0]
    owner=N(cfg=cfg,tok=tok,model_key=model,seed=SEEDS[0],cgrs_ids=cfg['cgrs_ids'])
    prompt=list(encode(tok,cfg,"Compute 2 + 2.")) if hasattr(tok,"apply_chat_template") else tok.encode("Question<think>\n")
    q=dict(question_id="toy",dataset=dataset,prompt=prompt)
    calls=[]
    def submit(ids,limit,stops,spec):
        probe=spec['probe']
        if probe:
            reply="x" if short else "x</think>" if method=='DEER' and model.startswith('qwen3') else "x }" if method=='DEER' else 'x}'
            if not any(x in reply for x in stops) and len(tok.encode(reply))<limit:
                reply='x'*(limit-len(tok.encode(reply)))+reply
            if short: reply=tok.eos_token
        elif bare_eos and not calls: reply='x'+tok.eos_token
        elif not calls or len([c for c in calls if c['probe']])<low_loops:
            text='z'
            if near:
                unit=' x'
                lo,hi=1,12000
                while lo<hi:
                    mid=(lo+hi)//2
                    if len(encode_ids(unit*mid))<9781:lo=mid+1
                    else:hi=mid
                text=unit*lo
            reply=text + ('Wait' if method=='DEER' else '\n\n')
        elif near and len(calls)==2: reply='</think>'
        elif method=='CGRS' and len(calls)==2 or (method=='DEER' and ((not marker and len(calls)==2) or (low_loops and len(calls)==2*low_loops))):
            reply='</think>'
        else: reply='4'+tok.eos_token
        tokens=tok.encode(reply,add_special_tokens=False)
        if probe and not short and not any(x in reply for x in stops):
            tokens=(tokens+[tok.encode('x',add_special_tokens=False)[-1]]*limit)[:limit]
        k=spec["probe"]
        rows=[]
        if k:
            for i in tokens:
                row=[(i,math.log(probe_score))]
                if k>1: row.extend([(x,-30.) for x in range(1,k)])
                elif not marker and (i==cfg['source']['close_think_id'] or tok.decode([i])=='</think>'): row.append((122,-2.))
                rows.append(row)
        stop=next((s for s in stops if s in reply),None)
        calls.append(dict(ids=ids,limit=limit,phase=spec["phase"],probe=k,stop=stops,gate=spec["gate"],tokens=tokens))
        result=N(prompt_token_ids=ids,outputs=[N(token_ids=tokens,finish_reason='stop',stop_reason=stop)],num_cached_tokens=0)
        return result, dict(tokens=tokens,events=[],rows=rows)
    session=Session(owner,q,method,"E1",1,None,submit)
    with tempfile.TemporaryDirectory() as tmp:
        result=paper_author(session,model,method,q,tmp)
    return result,calls



def check(ok,message):
    if not ok: raise ValueError(message)


def prompt_fixtures(tok,cfg,method):
    from .prompt_baselines import generate_prompt_baseline
    m='TALE' if method=='TALE-EP' else method
    settings=prompt_settings()[m]
    question='What is two plus two?'
    prompt=list(encode(tok,cfg,question))
    records=[]
    for estimate,want in ([('Budget: [[0]] then [[12]]',0),('[[12]][[3]]',12),('unknown',-1)] if m=='TALE' else [(None,None)]):
        class Script:
            def __init__(self): self.requests=[]
            def generate(self,ids,limit,*,phase=None):
                body=estimate if estimate is not None and not self.requests else '4'
                output=tok.encode(body,add_special_tokens=False)+[tok.eos_token_id]
                self.requests.append(dict(limit=limit,phase=phase,prompt_ids=ids,output_ids=output))
                return None,output,{}
        session=Script()
        session.cfg,session.tok=cfg,tok
        r=generate_prompt_baseline(session,tok,cfg,m,dict(question=question,prompt=prompt),settings,solve=solve)
        text=tok.decode(session.requests[-1]['prompt_ids'],skip_special_tokens=False)
        if m=='TALE':
            estimate_prefix=tok.decode(session.requests[0]['prompt_ids'],skip_special_tokens=False)
            check(r['estimated_budget']==want and r['estimate_last_id']==tok.eos_token_id and
                  r['G_estimate']==len(session.requests[0]['output_ids']) and len(session.requests)==3 and r['estimate_parse_success']==(want>=0) and
                  session.requests[0]['limit']==1024 and f'less than {want} tokens' in text,'Invalid TALE call chain')
            check(estimate_prefix.rstrip().endswith('</think>'),'TALE estimator thinking slot still open')
        else:
            tail=text.split(question,1)[-1]
            check(tail.count('<think>')==tail.count('</think>')==tail.count(settings['thought'])==1
                  and len(session.requests)==1 and not r['G_estimate'],'NoThinking prefill')
        records.append(dict(case='prefill' if m=='NoThinking' else 'estimate_'+str(want),requests=session.requests,result=r))
    return records


def head_fixtures(cfg):
    from .paper_worker import PaperWorker
    # Inject the exact prior precommit count into the production extension.
    # A compact vocabulary is sufficient to test the transition rules.
    c=dict(cfg,sr18={'Wait':0},source={'trigger_ids':[0],'close_think_id':3,'eos_ids':[4]})
    B=c['formal_main_budget'];boundary=int(B*c['think_ratio'])
    result=[]
    # At 9830 the engine is already in a separate native answer request.
    for start,top,closed,want in [(boundary-1,0,False,0),(boundary-1,4,False,4),
                                  (boundary-1,3,False,3),(0,0,True,0),(B-1,4,True,4)]:
        key='fixture'
        h=N(compute_logits=lambda x:x.clone())
        w=PaperWorker()
        w.get_model=lambda:h
        w.install_paper(c)
        spec=dict(call_key=key,mode='native' if closed else 'Vanilla')
        req=N(num_tokens=start+1,prompt_token_ids=[0],sampling_params=N(extra_args=dict(paper=spec)))
        w.model_runner=N(input_batch=N(req_ids=[key]),requests={key:req},seq_lens=N(np=[start+1]))
        w.paper_traces[key]=dict(tokens=[1]*start,events=[],rows=[],closed=closed,history=[],stream=None)
        logits=torch.full((1,5),-2.);logits[0,top]=1.
        observed=int(h.compute_logits(logits).argmax())
        e=w.take_paper_trace(key)['events'] if not closed else []
        check(observed==want and (observed!=top)==any(x.get('forced_close') for x in e),'Boundary mismatch')
        result.append(dict(position=start,top=top,closed=closed,committed=observed,events=e))
    return result


def author_cases(model,method,tok):
    cases=[]
    for dataset in ('AIME25','GPQA_D'):
        r,calls=author_fixture(model,method,dataset,tok=tok)
        expected=[0,1,0] if method=='DEER' else [0,5,0,0]
        check(r['termination']=='EOS' and [c['probe'] for c in calls]==expected,'Unexpected author states')
        check(calls[0]['ids']==list(encode(tok,paper_config(dict(revision=PAPER_MODELS[model]["revision"]),model),
                                        "Compute 2 + 2.")), 'Author initial prompt differs from Vanilla')
        check(calls[-1]['phase']=='answer' and calls[-1]['limit']==16384-r['thinking_tokens'] and
              tok.decode(calls[-1]['ids']).endswith(SEPARATOR), 'Shared answer mismatch')
        check(tok.decode(calls[1]['ids']).endswith(GPQA_SUFFIX)==(dataset=='GPQA_D'),'Dataset-specific suffix mismatch')
        if method=='DEER':
            check((calls[1]['stop']==['</think>'])==model.startswith('qwen3'),'DEER stop list mismatch')
            check(any(e.get('value')==1. and e.get('policy')=='avg2' for e in r['author_events']),'GM mismatch')
        else:
            check([c['gate'] is not None for c in calls]==[False,False,True,True] and calls[2]['gate']>.99,'Incorrect gate stage')
        check(sum(len(c['tokens']) for c in calls if c['probe'])==r['G_probe'] and
              sum(len(c['tokens']) for c in calls if not c['probe'])==r['G_main'],'Author ledger mismatch')
        cases.append(dict(case=dataset,requests=calls,observations=r['author_events'],terminal=r['author_terminal']))
    r,c=author_fixture(model,method,'AIME25',bare_eos=True,tok=tok)
    check(r['termination']=='EOS' and c[0]['tokens'][-1]==tok.eos_token_id and len(c)==2 and c[1]['phase']=='answer'
          and r['G_main']==sum(len(x['tokens']) for x in c if not x['probe'])
          and r['G_probe']==sum(len(x['tokens']) for x in c if x['probe']), 'Bare EOS interrupted author flow')
    cases.append(dict(case='bare thinking EOS',requests=c,termination=r['termination']))
    if method=='DEER':
        r,c=author_fixture(model,method,'AIME25',short=True,tok=tok)
        check(r['termination']=='METHOD_CONFIDENCE_FAILURE','Undefined GM should be reported')
        cases.append(dict(case='one-row probe',termination=r['termination']))
        r,c=author_fixture(model,method,'AIME25',probe_score=.1,low_loops=10,tok=tok)
        check(len([x for x in c if x['probe']])==10 and c[-2]['stop']==['</think>'], 'DEER judge boundary')
        cases.append(dict(case='ten judgments',stop_lists=[x['stop'] for x in c],main_tokens=r['G_main'],probe_tokens=r['G_probe']))
        r,c=author_fixture(model,method,'AIME25',probe_score=.1,near=True,tok=tok)
        check(len(c)==4 and len(c[0]['tokens'])>=9780 and c[2]['limit']==9830-len(c[0]['tokens'])
              and c[2]['phase']=='thinking' and r['transition_reason']=='natural', 'Unexpected DEER quota buffer')
        cases.append(dict(case='near quota',retokenized=r['author_terminal'][0]['retokenized_thinking_tokens'],
                          limits=[x['limit'] for x in c],termination=r['termination']))
        if model.startswith('qwen3'):
            r,c=author_fixture(model,method,'GPQA_D',marker=False,tok=tok)
            check(any(e.get('value')==0. for e in r['author_events']) and len(c)==4,'Last-entry marker guard')
            cases.append(dict(case='last-entry marker missing',requests=c,observations=r['author_events']))
    return cases


def report(runtime,model_key,method,destination):
    """Write the fidelity record under <destination>/<model_key>/<method>.

    A failed fixture is sealed as failed and raises. This command performs no LRM forwards.
    """
    from transformers import AutoTokenizer
    from .paper_store import put
    cfg=paper_config(runtime,model_key)
    tok=AutoTokenizer.from_pretrained(runtime['model_path'],local_files_only=True)
    check_model(Path(runtime['model_path']),cfg,tok)
    check(method in ('DEER','CGRS','Vanilla','TALE-EP','NoThinking'),'Unknown baseline')
    paths={'DEER':'vendor/upstream/DEER/'+('vllm-deer-qwen3.py' if model_key.startswith('qwen3') else 'vllm-deer.py'),
           'CGRS':'vendor/upstream/cgrs/crgs.py','TALE-EP':'vendor/upstream/TALE/TALE-EP.py',
           'NoThinking':'configs/prompt_baselines.json','Vanilla':'src/runner/paper_worker.py'}
    versions={'DEER':'c9dd19fbffa27f841cfe47502d015b63811b4d1b','CGRS':'27077bbca5a4b08fd3f6503d9e87b5fba7facddd',
              'TALE-EP':'2ffdf22531a292f75a653ecc4c381ef97c56df99','NoThinking':'arXiv:2504.09858v1 §3.1','Vanilla':'etcrc-paper-v0.2'}
    algorithm={'DEER':dict(policy='avg2',threshold=.95,max_checks=10,probe_logprobs=1,probe_T=1,probe_top_p=1),
               'CGRS':dict(delta=.9,probe_logprobs=5,probe_T=1,probe_top_p=1,ids=cfg['cgrs_ids']),
               'TALE-EP':dict(estimator_T=0,estimator_limit=1024,parse='first [[nonnegative ASCII integer]], missing=-1'),
               'NoThinking':dict(fixed_prefix='Okay, I think I have finished thinking.'),'Vanilla':dict(main_phases=['thinking','answer'])}
    relevant={paths[method],'src/runner/paper_transition.py','configs/paper/protocol.json','src/runner/paper.py','src/runner/paper_worker.py','src/runner/paper_online.py','src/runner/paper_fidelity.py',
              'src/runner/paper_repeats.py','src/runner/paper_rng.py','src/runner/paper_numerics.py','src/runner/prompt_baselines.py','configs/prompt_baselines.json'}
    if method in ('DEER','CGRS'):
        relevant.update(['vendor/methods.py','vendor/baseline58/cgrs_cpu.py','vendor/baseline58/cgrs_complete_v3.py','vendor/baseline58/cgrs_v3_components.py'])
    if method=='CGRS':relevant.add('vendor/upstream_patched/cgrs/crgs.py')
    hashes={str(p):hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sorted(relevant)}
    folder=Path(destination)/model_key/method;folder.mkdir(parents=True,exist_ok=True)
    rec=dict(model_key=model_key,model_revision=runtime['revision'],method=method,upstream=dict(version=versions[method],file=paths[method]),
             algorithm_profile=algorithm[method],matched_overrides=dict(main_temperature=0,top_p=1,B=16384,think_ratio=.6,context=32768,
                 separator=SEPARATOR,thinking_limit=9830,thinking_eos='answer',
                 prompt='shared initial IDs except NoThinking prefill and TALE budget instruction; author probes retained',rng='question/round Philox',rounds=N_REPEATS),
             adapter_sha256=hashes,template_sha256=cfg['model_profile']['template_sha256'],tokenizer_sha256=cfg['model_profile']['tokenizer_sha256'],
             environment=dict(python=platform.python_version(),torch=torch.__version__,numpy=importlib.metadata.version('numpy'),
                              transformers=importlib.metadata.version('transformers')),
             not_covered=['real model logits, GPU batch numerical equivalence, measured throughput and device memory'],
             status='failed',golden_fixtures=[])
    try:
        rec['golden_fixtures']=(author_cases(model_key,method,tok) if method in ('CGRS','DEER') else
                                head_fixtures(cfg) if method=='Vanilla' else prompt_fixtures(tok,cfg,method))
        if method in ('DEER','CGRS'): rec['golden_fixtures'].extend(numeric_fixtures(model_key,method,tok))
        rec['status']='passed_cpu_fixtures'
    except Exception as e:
        rec['failure']=f'{type(e).__name__}: {e}'
        raise
    finally:
        put(folder/'record.json',rec)
        receipt=hashlib.sha256((folder/'record.json').read_bytes()).hexdigest()+'  record.json\n'
        (folder/'SHA256SUMS').write_text(receipt)
    return rec


def numeric_fixtures(model,method,tok):
    from baseline58.cgrs_complete_v3 import checked_certainty
    from .paper_worker import PaperWorker,probe_sample
    from .paper_rng import ScientificStream
    cases=[]
    if method=='DEER':
        source=ROOT/'vendor/upstream/DEER'/('vllm-deer-qwen3.py' if model.startswith('qwen3') else 'vllm-deer.py')
        name='calculate_average_max_prob_from_logprobs'
        fn=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name==name)
        space={'torch':torch,'math':math}
        exec(compile(ast.Module(body=[fn],type_ignores=[]),str(source),'exec'),space)
        rows=[{i:N(logprob=math.log(p),decoded_token='</think>')} for i,p in enumerate((.5,1.,.902))]
        am,gm=[space[name](rows,policy) for policy in ('avg1','avg2')]
        check(gm<.95<am,'DEER GM/AM split')
        # Exercise the comparison in the pinned program on the exact equality.
        tests=[n.test for n in ast.walk(ast.parse(source.read_text())) if isinstance(n,ast.If) and
               'pred_prob' in ast.unparse(n.test) and 'args.threshold' in ast.unparse(n.test)]
        test=next(x for x in tests if 'thinking_limit_reached' in ast.unparse(x))
        outcome=eval(compile(ast.Expression(test),str(source),'eval'),dict(state=dict(pred_prob=.95),args=N(threshold=.95),thinking_limit_reached=False))
        check(not outcome,'Equality must continue')
        cases.append(dict(case='GM/AM and strict threshold',arithmetic=am,geometric=gm,equal_decision=bool(outcome)))
    else:
        source=ROOT/'vendor/upstream/cgrs/crgs.py'
        mod=ast.parse(source.read_text())
        fn=next(n for n in mod.body if isinstance(n,ast.FunctionDef) and n.name=='calculate_certrainty_score')
        import numpy as np
        space={'np':np,'math':math}
        exec(compile(ast.Module(body=[fn],type_ignores=[]),str(source),'exec'),space)
        for width in (5,6):
            rows=[{i:N(logprob=-float(i+1)) for i in range(width)}, {2:N(logprob=math.log(.6)),7:N(logprob=math.log(.2))}]
            got=checked_certainty(rows,space[fn.name])
            expected=1.+sum(p*math.log(p) for p in (.6,.2))/math.log(width)
            check(abs(got-expected)<1.e-12 and checked_certainty(rows[:1],space[fn.name])==0.,'Partial entropy/denominator')
            cases.append(dict(case='partial entropy',first_width=width,confidence=got,empty_tail_score=0.))
        gate_if=next(n for n in ast.walk(mod) if isinstance(n,ast.If) and ast.unparse(n.test)=='current_certainty_score > args.delta')
        assign=next(stmt for stmt in gate_if.body if isinstance(stmt,ast.Assign) and ast.unparse(stmt.targets[0])=='suppression_probability')
        c=paper_config(dict(revision=PAPER_MODELS[model]['revision']),model)
        mask=c['cgrs_ids'];top=mask[0];fallback=0
        for C,expected in ((.90,None),(.95,.5),(1.,1.)):
            ns=dict(current_certainty_score=C,args=N(delta=.9))
            prob=(eval(compile(ast.Expression(assign.value),str(source),'eval'),ns) if
                  eval(compile(ast.Expression(gate_if.test),str(source),'eval'),ns) else None)
            check((prob is None and expected is None) or (prob is not None and abs(prob-expected)<1.e-12),'Gate probability')
            if prob is not None:
                for draw in (.25,.75):
                    head=N(compute_logits=lambda x:x.clone())
                    worker=PaperWorker();worker.get_model=lambda:head;worker.install_paper(c)
                    key='gate'
                    spec=dict(mode='gate',gate=prob,cgrs_ids=mask,call_key=key)
                    req=N(num_tokens=1,prompt_token_ids=[0],sampling_params=N(extra_args=dict(paper=spec)))
                    worker.model_runner=N(input_batch=N(req_ids=[key]),seq_lens=N(np=[1]),requests={key:req})
                    worker.paper_traces[key]=dict(tokens=[],rows=[],events=[],closed=False,history=[],stream=N(uniform=lambda:draw,draws=1))
                    raw=torch.full((1,max(mask)+1),-1.)
                    raw[0,mask]=torch.arange(len(mask),0,-1).float();raw[0,fallback]=.5
                    actual=head.compute_logits(raw)
                    check(int(actual.argmax())==(fallback if draw<prob else top) and
                          int((~actual.isfinite()).sum())==(len(mask) if draw<prob else 0),'Whole-set gate mask')
            cases.append(dict(case='gate activation',confidence=C,probability=prob,masked_set=mask))
        token,row,u=probe_sample(torch.tensor([-50.,-50.,0.,0.,0.,0.,0.,-.2]),N(uniform=lambda:.99),5)
        check(token==7 and [i for i,_ in row]==[7,2,3,4,5,6],'Sampled-first row order')
        cases.append(dict(case='sampled outside top 5',sampled=token,ordered_ids=[i for i,_ in row]))
    return cases

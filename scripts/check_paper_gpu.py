"""Bounded hardware acceptance on synthetic questions; never produces paper results."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
from tempfile import TemporaryDirectory
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'vendor')]
from runner.profiles import PAPER_MODELS,paper_config
from runner.cli import encode,check_model
from runner.paper_store import put

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',choices=PAPER_MODELS,required=True);p.add_argument('--model-dir',required=True)
    p.add_argument('--gpu',required=True);p.add_argument('--memory',type=float,required=True)
    p.add_argument('--part',choices=('online','natural'),required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--methods',nargs='+',default=['Vanilla','AlwaysSuppress'],choices=['Vanilla','AlwaysSuppress','RandomSuppress-0.5','NoThinking','TALE-EP','DEER','CGRS','ETCRC'])
    p.add_argument('--compare-serial',action='store_true',help='repeat Vanilla with one in-flight question and report token divergence')
    p.add_argument('--trigger-prompts',action='store_true',help='synthetic requests explicitly ask for Wait to exercise the frozen head')
    a=p.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES=a.gpu,VLLM_USE_V1='1',VLLM_NO_USAGE_STATS='1',VLLM_WORKER_MULTIPROC_METHOD='spawn',HF_HUB_OFFLINE='1')
    os.environ['PYTHONPATH']=os.pathsep.join(map(str,[ROOT/'src',ROOT/'vendor']))
    rt=dict(model_profile=a.model,model_path=str(Path(a.model_dir).resolve()),revision=PAPER_MODELS[a.model]['revision'],gpu_memory_utilization=a.memory)
    from transformers import AutoTokenizer
    cfg=paper_config(rt,a.model,'eval_ratio06_b16384' if a.part=='online' else 'collect_ratio06_b16384')
    tok=AutoTokenizer.from_pretrained(rt['model_path'],local_files_only=True);check_model(Path(rt['model_path']),cfg,tok)
    qs=[dict(question_id='synthetic-'+str(i),dataset='math',question=f'Calculate {i} + {i}.',reference=str(2*i)) for i in (1,2)]
    if a.trigger_prompts:
        for q in qs:
            q['question']='Begin your reasoning with the single English word Wait, then double-check this arithmetic. '+q['question']
    evidence=dict(evidence='GPU synthetic smoke; NOT an official dataset or benchmark',model=a.model,revision=rt['revision'],
                  bounded_new_tokens=128 if a.part=='natural' else 16384,questions=len(qs),part=a.part,rows=[])
    start=time.monotonic()
    if a.part=='online':
        from runner.paper_online import Online
        from runner.paper_grade import Grader
        with Online(rt,a.model,cfg,concurrency=2) as eng, Grader() as grade, TemporaryDirectory() as tmp:
            import numpy as np
            import torch
            from runner.paper_store import file_hash
            fixture=None
            if 'ETCRC' in a.methods:
                width=PAPER_MODELS[a.model]['hidden_size']
                from runner.etcrc import METHOD, network
                head=network(width)
                with torch.no_grad():
                    head[-1].weight.zero_()
                    head[-1].bias.fill_(2.)
                fp=Path(tmp)/'prep.npz'
                np.savez(fp,mean=np.zeros(width),scale=np.ones(width))
                fixture=str(Path(tmp)/'known_positive_score.pt')
                torch.save(dict(method=METHOD,family='FullHidden',dimension=width,weights=head.state_dict(),
                                center=torch.zeros(7),spread=torch.ones(7),coef=torch.zeros(8),
                                prep_file=fp.name,prep_sha256=file_hash(fp)),fixture)
                evidence['controller']='synthetic constant positive logit, full-width GPU Hidden; no learned performance claim'
            concurrent=None
            for method in a.methods:
                answers=list(eng.run(method,qs,stage='smoke',repeat=1,checkpoint=fixture if method=='ETCRC' else None))
                if method=='Vanilla':concurrent={a['question_id']:a['output_ids'] for a in answers}
                assert len(answers)==len(qs)
                for ans in answers:
                    q=next(q for q in qs if q['question_id']==ans['question_id'])
                    g=grade(q,ans)
                    assert g['correct'] in (0,1),g
                    assert sum(len(c['ids']) for c in ans['calls'])==sum(ans[k] for k in ('G_main','G_estimate','G_probe'))
                    active=[e for e in ans['events'] if e.get('kind')=='sr18']
                    if method=='ETCRC' and any(abs(e['p_S']-.88079708)>1e-5 or e['requested_action']!='S' for e in active):
                        raise AssertionError('Known full-width probe did not execute correctly')
                    evidence['rows'].append(dict(qid=q['question_id'],method=method,sr18_events=len(active),
                                                 suppresses=sum(e['actual_action']=='S' for e in active),total=sum(len(c['ids']) for c in ans['calls']),
                                                 events=len(ans['events']),termination=ans['termination'],grade=g['correct'],
                                                 calls=len(ans['calls']),max_inflight=ans['max_active']))
                put(a.output.with_suffix('.progress.json'),evidence)
            if a.trigger_prompts and 'ETCRC' in a.methods and not sum(row['sr18_events'] for row in evidence['rows'] if row['method']=='ETCRC'):
                raise AssertionError('Probe did not see a real decision: retain the negative smoke observation')
            if a.compare_serial:
                assert concurrent is not None,'--compare-serial requires Vanilla'
                eng.reset_prefix_cache()
                diffs=[]
                for ans in eng.run('Vanilla',qs,stage='smoke',repeat=1,concurrency=1):
                    x=concurrent[ans['question_id']];y=ans['output_ids']
                    first=next((i for i,(u,v) in enumerate(zip(x,y)) if u!=v),None)
                    if first is None and len(x)!=len(y):first=min(len(x),len(y))
                    diffs.append(dict(qid=ans['question_id'],first_divergence=first,serial=len(y),batched=len(x)))
                evidence['serial_comparison']=diffs
    else:
        from runner.paper_tree import NaturalEngine
        with TemporaryDirectory() as tmp:
            eng=NaturalEngine(rt,cfg['source'],tmp,batch_size=2)
            try:
                requests=[dict(id=q['question_id'],prompt_token_ids=encode(tok,cfg,q['question']),prefix_ids=[],history=[],
                        folder=str(Path(tmp)/q['question_id']),max_new_tokens=128) for q in qs]
                for ans in eng.run_batch(requests):
                    assert ans['token_ids'] and len(ans['token_ids'])<=128
                    evidence['rows'].append(dict(qid=ans['id'],tokens=len(ans['token_ids']),events=len(ans['events']),
                                                 forced_close=sum(bool(t[4]) for t in ans['trace'])))
            finally:eng.engine.llm_engine.engine_core.shutdown()
    evidence['elapsed_seconds_including_init']=time.monotonic()-start
    put(a.output,evidence)
    print(json.dumps(evidence))
if __name__=='__main__':main()

"""Synthetic hardware evidence strictly for CPU tests, stored in test temporary directories."""
from runner.paper_cells import run_shard
from runner.paper_store import put,digest

def fixture_shard(root,folder,ident,idx,questions,generate,grade):
    from pathlib import Path
    from runner.profiles import PAPER_MODELS
    revision=PAPER_MODELS[ident['model_key']]['revision']
    host=dict(model=ident['model_key'],release=ident['release_digest'],environment={'fixture':True},revision=revision)
    h=digest(host);p=Path(root)/'release/hosts'/h;put(p/'environment.json',host)
    instance='0'*32
    checks=[dict(tag=t,prompt=[i],returned_prompt=[i],batch=[t],raw=i,projected=i,tokens=[i],
                 max_logit_error=0,hidden_sha256=digest([i])) for i,t in enumerate(('0-0','1-1'))]
    put(p/'prefill'/(instance+'.json'),dict(host_digest=h,engine_instance=instance,model_key=ident['model_key'],
        revision=revision,engine='online',batch_checked=False,checks=checks,schema='paper-engine-prefill-v1'))
    def wrapped(qs,observer):
        for a in generate(qs):
            qid=a['question_id']
            for i,c in enumerate(a['calls']):
                rid=digest([qid,i]);observer('start',qid,rid,c['role']);observer('end',qid,rid,c['role'],len(c['ids']))
            yield dict(a,engine_instance=instance)
    return run_shard(folder,ident,idx,questions,wrapped,grade,execution=dict(host_digest=h,command=['test'],concurrency=1))

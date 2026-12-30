"""Synthetic hardware evidence strictly for CPU tests, stored in test temporary directories."""
from runner.paper_cells import run_shard
from runner.paper_store import put,digest

def fixture_fidelity(root,model,method,host,release='lock'):
    from pathlib import Path
    from runner.paper_fidelity_receipt import BASELINES
    from runner.paper_store import file_hash,read
    from runner.profiles import ROOT
    if method not in BASELINES:return
    rel=Path('release/fidelity')/model/method
    f=Path(root)/rel/host/'record.json'
    if not f.exists():
        put(f,dict(read(ROOT/rel/'record.json'),release_digest=release,host_digest=host))
        (f.parent/'SHA256SUMS').write_text(file_hash(f)+'  record.json\n')


def fixture_online_host(root,ident,*,host_name=None,gpu=None,concurrency=1):
    from pathlib import Path
    from runner.profiles import PAPER_MODELS
    from runner.paper_fidelity_receipt import shard_method
    revision=PAPER_MODELS[ident['model_key']]['revision']
    host=dict(model=ident['model_key'],release=ident['release_digest'],environment={'fixture':True},revision=revision)
    if gpu:host['environment']['gpu']=gpu
    if host_name:host['environment']['host']=host_name
    h=digest(host);p=Path(root)/'release/hosts'/h;put(p/'environment.json',host)
    fixture_fidelity(root,ident['model_key'],shard_method(ident),h,ident['release_digest'])
    instance=('1' if concurrency>1 else '0')*32
    checks=[dict(tag=t,prompt=[i],returned_prompt=[i],batch=[t],raw=i,projected=i,tokens=[i],
                 max_logit_error=0,hidden_sha256=digest([i])) for i,t in enumerate(('0-0','1-1'))]
    if concurrency>1:
        for i in range(2):
            checks.append(dict(checks[i],tag=f'2-{i}',batch=['2-0','2-1'],relative_hidden_l2=0,other_prompt_l2=1))
    put(p/'prefill'/(instance+'.json'),dict(host_digest=h,engine_instance=instance,model_key=ident['model_key'],
        revision=revision,engine='online',batch_checked=concurrency>1,checks=checks,schema='paper-engine-prefill-v1'))
    return h,instance


def fixture_shard(root,folder,ident,idx,questions,generate,grade,*,host_name=None,gpu=None):
    from runner.paper_fidelity_receipt import shard_method
    from runner.paper_store import contract
    h,instance=fixture_online_host(root,ident,host_name=host_name,gpu=gpu)
    dataset={v:k for k,v in contract()['dataset_aliases'].items()}
    dataset['MATH_validation']='math'
    def wrapped(qs,observer):
        for a in generate(qs):
            qid=a['question_id']
            for i,c in enumerate(a['calls']):
                rid=digest([qid,i]);observer('start',qid,rid,c['role']);observer('end',qid,rid,c['role'],len(c['ids']))
            # Minimal generators omit route metadata supplied by Online in production.
            route=dict(stage=ident.get('stage'), repeat=ident.get('repeat'), method=shard_method(ident),
                       dataset=dataset.get(ident.get('dataset')))
            yield {**route, **a, 'engine_instance':instance}
    execution=dict(host_digest=h,command=['test'],concurrency=1)
    if ident.get('stage')=='E6':execution['seed']=ident['engine_seed']
    return run_shard(folder,ident,idx,questions,wrapped,grade,execution=execution)


def fixture_collection(root, model='toy', revision='abc', campaign='campaign', release='freeze', host_name=None):
    from pathlib import Path
    host=dict(model=model,revision=revision,release=release,environment={'fixture':'natural'})
    if host_name:host['environment']['host']=host_name
    h=digest(host);path=Path(root)/'release/hosts'/h
    put(path/'environment.json',host)
    rt=dict(revision=revision,_model_key=model,_host_digest=h,_prefill_dir=str(path/'prefill'))
    return rt,dict(campaign_id=campaign,release_digest=release,campaign_root=root)


def fixture_natural_prefill(runtime, concurrency):
    from pathlib import Path
    import uuid
    uid=uuid.uuid4().hex
    checks=[]
    for group in [['0-0'],['1-1']]+([['2-0','2-1']] if concurrency>=2 else []):
        for tag in group:
            i=int(tag[-1])
            row=dict(tag=tag,prompt=[i],returned_prompt=[i],batch=group,raw=i,projected=i,tokens=[i],
                     max_logit_error=0,hidden_sha256=digest([i]))
            if len(group)==2:row.update(relative_hidden_l2=0,other_prompt_l2=1)
            checks.append(row)
    pre=dict(host_digest=runtime['_host_digest'],engine_instance=uid,model_key=runtime['_model_key'],
             revision=runtime['revision'],engine='natural',concurrency=concurrency,batch_checked=concurrency>=2,
             checks=checks,schema='paper-engine-prefill-v1')
    put(Path(runtime['_prefill_dir'])/(uid+'.json'),pre)
    return pre

"""Paper v0.2 scheduling. Scientific identities never depend on host or GPU number."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
import time
from contextlib import ExitStack
from .cli import check_model,encode
from .paper_repeats import REPEATS, SEEDS, seed_for_repeat
from .paper_environment import data_location,native_bf16_capability
from .paper_cells import question_digest,run_stream,validated_grades
from .paper_review import PendingGrades
from .paper_latency import MODEL as E6_MODEL
from .paper_audits import E5_MODELS
from .paper_store import (campaign_root,contract,csv_rows,digest,file_hash,json_rows,matrix_path,
                         once,put,read,release,resolve_config,select_candidate,verify_weights)
from .profiles import PAPER_DIR,PAPER_MODELS,ROOT,paper_config

METHODS=('tree','vanilla','as','random','nothinking','tale','deer','cgrs')
TOOLS=('plan','doctor','collect','fit','validate','select','e5','e6','status','report','export','import','fidelity','review')
FAMILIES=('full_hidden','cheap','pca32_hidden','pca32_hidden_plus_cheap')
SIZES={'MATH500':500,'AMC23':40,'AIME24':30,'AIME25':30,'GPQA_D':198}


def _indices(value):
    try:
        parts = tuple(int(x) for x in value.split(','))
    except ValueError as exc:
        raise argparse.ArgumentTypeError('Expected comma-separated shard indices') from exc
    if not parts or min(parts) < 0 or len(set(parts)) != len(parts):
        raise argparse.ArgumentTypeError('Expected distinct nonnegative shard indices')
    return tuple(sorted(parts))


def options():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False,
        epilog='Omit shard options for continuous scheduling. Use e6 --gpu ID to run or '
               'resume independent timing on an idle GPU, or e6 alone to verify it on CPU.')
    p.add_argument('command',choices=METHODS+TOOLS)
    p.add_argument('--model',choices=tuple(PAPER_MODELS))
    p.add_argument('--workspace',type=Path,default=Path(os.getenv('ETCRC_WORKSPACE',ROOT)))
    p.add_argument('--campaign',default=os.getenv('ETCRC_CAMPAIGN','paper02_optimization_v1'))
    p.add_argument('--runtime',type=Path);p.add_argument('--model-dir',type=Path)
    p.add_argument('--data-dir',type=Path);p.add_argument('--gpu',help='one physical GPU')
    p.add_argument('--memory',type=float,help='fraction of total device memory')
    p.add_argument('--batch-size',type=int,help='number of questions in flight')
    p.add_argument('--feature',choices=FAMILIES,default='full_hidden')
    p.add_argument('--depth',type=int,choices=(1,2,3,4,5),default=3)
    p.add_argument('--e4',action='store_true',help='use the E4 training archive and controller, including for K3')
    p.add_argument('--repeat',type=int,choices=REPEATS)
    p.add_argument('--dataset',choices=tuple(SIZES))
    scope=p.add_mutually_exclusive_group()
    scope.add_argument('--shard',type=int,help='one zero-based shard of up to 25 questions')
    scope.add_argument('--shards',type=_indices,help='stream only these shards, e.g. 0,2,4')
    p.add_argument('--test-only',action='store_true',help='tree: require a previously selected controller')
    p.add_argument('--epoch',type=int,choices=(40,160,600),help='validate one candidate')
    p.add_argument('--method',choices=METHODS,help='plan or fidelity method')
    p.add_argument('--review-id', help='resolve one guarded answer by its review digest')
    p.add_argument('--correct', type=int, choices=(0,1))
    p.add_argument('--reason', help='explain the review decision recorded with the grade')
    p.add_argument('--background',action='store_true',help='detach worker and write a persistent log')
    p.add_argument('--bundle',type=Path);p.add_argument('--include',action='append',help='export subtree relative to campaign')
    return p


def panels(data,spec):
    from collections import Counter
    from .paper_gpqa import materialize
    from .paper_panels import check_splits
    paths=[Path(data)/spec['panels']['collection_file'],materialize(data,PAPER_DIR,spec['panels'],check=True)]
    if [file_hash(p) for p in paths]!=[spec['panels'][k+'_sha256'] for k in ('collection','evaluation')]:
        raise ValueError('Wrong question panel bytes')
    c,e=[json_rows(p) for p in paths]
    check_splits(c,e,spec['panels'])
    train=[x for x in c if x['partition']=='train']
    valid=[dict(x,dataset='math') for x in c if x['partition']=='validation']
    aliases=spec['dataset_aliases']
    if (len(c)!=600 or len(train)!=500 or len(valid)!=100 or len({x['group_id'] for x in c})!=600 or
        len({x['question_id'] for x in c+e})!=len(c)+len(e) or Counter(aliases[x['dataset']] for x in e)!=SIZES):
        raise ValueError('Question partition, uniqueness or panel sizes changed')
    from .paper_audits import verify_indices
    verify_indices(e, spec)
    return train,valid,e


def runtime(a):
    path=a.runtime or ROOT/'configs'/f'runtime.paper.{a.model}.local.json'
    rt=read(path) if path.exists() else {}
    if a.runtime and not a.runtime.is_file():raise FileNotFoundError(a.runtime)
    rt.setdefault('revision',PAPER_MODELS[a.model]['revision'])
    if a.model_dir:rt['model_path']=str(a.model_dir.resolve())
    if 'model_path' not in rt:raise ValueError(f'Missing runtime {path}; run setup_paper.sh first or supply --model-dir')
    rt['model_path']=str(Path(rt['model_path']).expanduser().resolve())
    rt['gpu']=str(a.gpu if a.gpu is not None else rt.get('gpu','0'))
    if ',' in rt['gpu']:raise ValueError('This executor uses one device per process')
    rt['gpu_memory_utilization']=a.memory if a.memory is not None else rt.get('gpu_memory_utilization',.85)
    if not 0<rt['gpu_memory_utilization']<=1:raise ValueError('Invalid GPU memory fraction')
    os.environ.update(CUDA_VISIBLE_DEVICES=rt['gpu'],HF_HUB_OFFLINE='1',VLLM_USE_V1='1',VLLM_NO_USAGE_STATS='1',
                      VLLM_WORKER_MULTIPROC_METHOD='spawn',NVIDIA_TF32_OVERRIDE='0',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    return rt


def environment(rt):
    pkgs={}
    for k in ('numpy','torch','vllm','transformers','safetensors','sympy','math-verify','tokenizers'):
        try:pkgs[k]=importlib.metadata.version(k)
        except importlib.metadata.PackageNotFoundError:pass
    nvidia=subprocess.run(['nvidia-smi','-i',rt['gpu'],'--query-gpu=index,uuid,name,driver_version,memory.total,compute_cap',
                           '--format=csv,noheader'],capture_output=True,text=True,check=True)
    result=nvidia.stdout.strip()
    if len(result.splitlines())!=1:
        raise ValueError('Expected exactly one assigned GPU')
    index,details=result.split(',',1)
    gpu,cap=details.rsplit(',',1)
    if not index.strip().isdigit():raise ValueError('Invalid physical GPU index')
    return dict(host=socket.gethostname(),python=platform.python_version(),packages=pkgs,
                gpu=gpu.strip(),gpu_index=int(index),compute_capability=native_bf16_capability(cap),utilization=rt['gpu_memory_utilization'],tp=1)


def preflight(rt,key,root,release_id):
    cfg=paper_config(rt,key)
    env=environment(rt)
    # vLLM 0.10.2 parses each CUDA_VISIBLE_DEVICES entry as an integer for NVML.
    # Resolve user-supplied indices and UUIDs on this host before CUDA initialization.
    os.environ.update(CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=str(env['gpu_index']))
    from transformers import AutoTokenizer
    required={'vllm':'0.10.2','torch':'2.8.0','transformers':'4.55.4','numpy':'2.2.6'}
    mismatch={k:(env['packages'].get(k),v) for k,v in required.items()
              if env['packages'].get(k,'').split('+')[0]!=v}
    if mismatch:raise ValueError(f'Runtime differs from evaluation lock: {mismatch}')
    verify_weights(rt,key,root.parent.parent.parent/'.cache'/'etcrc-weight-verification')
    tok=AutoTokenizer.from_pretrained(rt['model_path'],local_files_only=True)
    check_model(Path(rt['model_path']),cfg,tok)
    ids=encode(tok,cfg,'Calculate 2 + 2.')
    evidence=dict(environment=env,release=release_id,model=key,revision=rt['revision'],smoke_prompt_ids=ids)
    rt['_host_digest']=digest(evidence)
    rt['_prefill_dir']=str(root/'release'/'hosts'/rt['_host_digest']/'prefill')
    rt['_model_key']=key
    once(root/'release'/'hosts'/rt['_host_digest']/'environment.json',evidence)
    return env


def blocks(questions,index=None):
    ids=range((len(questions)+24)//25)
    if index is not None:
        selected = (index,) if isinstance(index, int) else index
        if any(i not in ids for i in selected):
            raise ValueError(f'No shard {index} in {len(questions)} questions')
        ids = selected
    for i in ids:yield i,questions[25*i:25*i+25]


def ident(lock,campaign,row,stage,dataset,repeat,qs,ck=None):
    digest_cfg=digest([lock,row['config_id'],stage,ck,repeat])
    return dict(campaign=campaign,release_digest=lock,stage=stage,profile='eval_ratio06_b16384',
                config_id=row['config_id'],config_digest=digest_cfg,model_key=row['model_key'],dataset=dataset,
                repeat=repeat,engine_seed=seed_for_repeat(repeat),panel_digest=digest([question_digest(q) for q in qs]),
                checkpoint_sha256=ck)


def test_folder(root,row,dataset,repeat):
    return matrix_path(root,row['cell_path']).parent.parent/dataset/f'r{repeat:02d}'


def controller(root,row):
    if not row['controller_dir']:raise ValueError('This method has no controller')
    return matrix_path(root,row['controller_dir'])


def candidates(root,row,release_digest,campaign,collection_cache=None):
    from .paper_collection_proof import collection_proof
    from .paper_tree import ALIASES,TRAIN_SEED,sha
    from . import etcrc
    from .policy import Actor
    import torch
    import numpy as np
    folder=controller(root,row)/'fit'
    archive=matrix_path(root,row['train_archive'])
    manifest=read(archive/'manifest.json')
    provenance=collection_proof({} if collection_cache is None else collection_cache,root,archive,campaign,release_digest)
    frozen=contract()['panels']
    if sha(manifest['ids'])!=frozen['train_ids_sha256'] or manifest['panel_sha256']!=frozen['train_rows_sha256']:
        raise ValueError('Controller archive differs from frozen training panel')
    version=sha(manifest)
    model=row['model_key'];depth=int(row['train_depth']);family=ALIASES[row['feature_family']]
    revision=PAPER_MODELS[model]['revision']
    fit=read(folder/'models.json')
    if any(fit.get(k)!=v for k,v in dict(recipe=etcrc.recipe(),model_key=model,revision=revision,depth=depth,family=family,
            version=version,release_digest=release_digest,prep_file='prep.npz').items()):
        raise ValueError('Controller training configuration mismatch')
    if (manifest['model_key'],manifest['revision'],manifest['depth'])!=(model,revision,int(archive.name[1:])):
        raise ValueError('Wrong collection for controller')
    if file_hash(folder/'prep.npz')!=fit['prep_sha256']:raise ValueError('Invalid normalization data')
    if file_hash(folder/'training.json')!=fit['training_sha256']:raise ValueError('Invalid training record')
    training=read(folder/'training.json')
    checks=[]
    if len(training.get('producer_sha256',[]))!=len(manifest['ids']):raise ValueError('Missing fit producer receipts')
    for i,qid in enumerate(manifest['ids']):
        view=archive/'views'/f'k{depth}'/f'{i:04d}.json'
        checksum=file_hash(view)
        receipt=read(archive/f'{i:04d}'/'result.json')
        if (receipt['question_id'],receipt['version'],receipt['views'][f'k{depth}'])!=(qid,version,checksum):
            raise ValueError('Changed archive view receipt')
        provenance.compact(qid,receipt,training['producer_sha256'][i])
        checks.append(checksum)
    if checks!=training['view_sha256'] or fit['inputs']!=sha([version,checks,training['producer_sha256'],depth,family,TRAIN_SEED,etcrc.recipe()]):
        raise ValueError('Controller training views changed')
    if family.startswith('PCA32'):
        path=archive/'transforms'/f'k{depth}'/'pca32.npz'
        if (file_hash(path)!=fit['shared_pca_sha256'] or read(path.parent/'identity.json')!=
                dict(source=sha([version,checks,depth]),sha256=file_hash(path))):
            raise ValueError('Changed shared PCA32 artifact')
        with np.load(path) as shared,np.load(folder/'prep.npz') as prep:
            if any(not np.array_equal(shared[k],prep[k]) for k in ('mean','basis','pca_scale')):
                raise ValueError('Controller preprocessing differs from shared PCA32')
    if tuple(c['epoch'] for c in fit['models'])!=etcrc.EPOCHS:raise ValueError('Wrong candidate epochs')
    for c in fit['models']:
        name=f"e{c['epoch']}"
        if c['name']!=name or c['file']!=name+'.pt' or c['seed']!=TRAIN_SEED or file_hash(folder/c['file'])!=c['sha256']:
            raise ValueError('Changed candidate')
        payload=torch.load(folder/c['file'],map_location='cpu',weights_only=True)
        expected=dict(epoch=c['epoch'],release_digest=fit['release_digest'],model_key=model,model_revision=revision,depth=depth,family=family,inputs=fit['inputs'],
                      prep_file='prep.npz',prep_sha256=fit['prep_sha256'],method=etcrc.METHOD)
        if any(payload.get(k)!=v for k,v in expected.items()):raise ValueError('Checkpoint identity differs')
        actor=Actor(folder/c['file'])
        if family!='Cheap' and actor.mean.numel()!=PAPER_MODELS[model]['hidden_size']:
            raise ValueError('Controller normalization width differs from backbone')
    return fit['models']


def selected(root,row,release_id,campaign,valid,*,collection_cache=None):
    return validate_receipts(root,row,valid,release_id,campaign,verify_only=True,collection_cache=collection_cache)['checkpoint']


def validate_receipts(root,row,valid,lock,campaign,verify_only=False,collection_cache=None):
    cd=controller(root,row);cs=candidates(root,row,lock,campaign,collection_cache);evidence={}
    if read(cd/'fit'/'models.json').get('release_digest')!=lock:raise ValueError('Wrong training release')
    all_rows={}
    for c in cs:
        graded=[]
        for r in REPEATS:
            v=cd/'validation'/c['name']/f'r{r:02d}'
            graded+=validated_grades(v,valid,ident(lock,campaign,row,'validation','MATH_validation',r,valid,c['sha256']))
            for i,_ in blocks(valid):
                f=v/'shards'/f's{i:04d}'/'COMPLETE.json';evidence[str(f.relative_to(root))]=file_hash(f)
        all_rows[c['epoch']]=graded
    selection=select_candidate(cs,all_rows,[q['question_id'] for q in valid])
    receipt=dict(selection,release_digest=lock,validation_seals=evidence,fit_sha256=file_hash(cd/'fit'/'models.json'))
    if verify_only:
        if read(cd/'fit'/'selected.json')!=receipt:raise ValueError('Changed selected controller or validation evidence')
    else:once(cd/'fit'/'selected.json',receipt)
    return selection


def generate_cells(a,root,row,lock,rt,valid,tests,validation=False,all_options=False):
    from .paper_online import Online
    from .paper_grade import Grader
    aliases=contract()['dataset_aliases']
    cd=controller(root,row) if row['method']=='ETCRC' else None
    if validation:
        cs=candidates(root,row,lock,a.campaign)
        if read(cd/'fit'/'models.json').get('release_digest')!=lock:raise ValueError('Wrong training release')
        if a.epoch and not all_options:cs=[c for c in cs if c['epoch']==a.epoch]
    else:cs=[selected(root,row,lock,a.campaign,valid) if cd else None]
    loops=REPEATS if all_options or a.repeat is None else [a.repeat]
    normal_size=a.batch_size or (4 if row['method'] in ('DEER','CGRS') else 8)
    deferred=[]
    for repeat in loops:
        with Grader() as grader, ExitStack() as stack:
            eng=None
            for c in cs:
                cfile=str(cd/'fit'/c['file']) if c else None
                datasets=['MATH_validation'] if validation else ([a.dataset] if a.dataset else SIZES.keys())
                for ds in datasets:
                    qs=valid if validation else [q for q in tests if aliases[q['dataset']]==ds]
                    stage='validation' if validation else row['experiment_owner']
                    cell=(cd/'validation'/c['name']/f'r{repeat:02d}') if validation else test_folder(root,row,ds,repeat)
                    key=ident(lock,a.campaign,row,stage,ds,repeat,qs,c['sha256'] if c else None)
                    def generate(todo, call_observer):
                        nonlocal eng
                        if eng is None:
                            eng=stack.enter_context(Online(rt,a.model,concurrency=normal_size,seed=seed_for_repeat(repeat)))
                        yield from eng.run(row['method'],todo,stage=stage,repeat=repeat,
                                           checkpoint=cfile,call_observer=call_observer)

                    def sealed(i):
                        print(f'{stage} {row["config_id"]} {ds} r{repeat:02d} s{i:04d} sealed',flush=True)

                    groups=blocks(qs, None if all_options else (a.shards or a.shard))
                    execution=dict(host_digest=rt['_host_digest'],command=list(sys.argv),concurrency=normal_size,
                                   gpu=rt['gpu'],seed=seed_for_repeat(repeat),chunked_prefill=True,
                                   prefix_caching=True,tp=1)
                    try:
                        run_stream(cell,key,groups,generate,grader,execution=execution,on_seal=sealed)
                    except PendingGrades as exc:
                        deferred.append(str(exc))
                        print(exc, file=sys.stderr, flush=True)

    if deferred:
        raise PendingGrades(f'{len(deferred)} cells pending. {deferred[0]}')


def _tree_row(a):
    # A collection lease names the physical archive, which can be deeper
    # than the E1 training view (Qwen3-8B still collects K4 for E1/E3).
    if a.command=='collect' and not a.e4 and a.feature=='full_hidden' and a.depth!=3:
        main=resolve_config(a.model,'tree')
        if main['train_archive'].endswith(f'/k{a.depth}'):
            return main
    return resolve_config(a.model,'tree',a.feature,a.depth,e4=a.e4)


def run(a):
    spec=contract();root=campaign_root(a.workspace,a.campaign)
    if a.command in ('plan','status'):
        # Historical campaigns may still contain results for retired configurations.
        rows=csv_rows('RUN_MATRIX.csv')
        completed=sum(1 for row in rows for r in REPEATS
                      for _ in matrix_path(root,row['output_dir']).glob(f'*/r{r:02d}/shards/*/COMPLETE.json'))
        info=dict(campaign=str(root),expected=spec['expected'],repeat_ids=list(REPEATS),
                  engine_seeds=list(SEEDS),complete_test_shards=completed)
        if a.command=='status':
            selected_count=sum((controller(root,row)/'fit/selected.json').is_file()
                               for row in rows if row['controller_dir'])
            return dict(info,selected=selected_count)
        if a.model:rows=[r for r in rows if r['model_key']==a.model]
        if a.method and a.model:rows=[_tree_row(a) if a.method=='tree' else resolve_config(a.model,a.method,a.feature,a.depth)]
        return dict(info,models=list(PAPER_MODELS),
                    configs=[dict(id=r['config_id'],owner=r['experiment_owner'],path=str(matrix_path(root,r['output_dir']))) for r in rows],
                    source='on-disk receipt count; report verifies contents')
    lock=release(root)
    if a.command=='review':
        from .paper_review import reviews
        return reviews(root,lock,a.review_id,a.correct,a.reason)
    if a.command in ('export','import'):
        from .paper_transfer import export_bundle,import_bundle
        if not a.bundle:raise ValueError('Supply --bundle')
        args=dict(release_digest=lock,campaign_id=a.campaign)
        if a.command=='import':return import_bundle(a.bundle,root,**args)
        if not a.include:raise ValueError('Supply one or more --include campaign-relative paths')
        return export_bundle(root,a.bundle,a.include,**args)
    if a.command=='e6':a.model=E6_MODEL
    rtpath=a.runtime or (ROOT/'configs'/f'runtime.paper.{a.model}.local.json' if a.model else None)
    if a.runtime and not a.runtime.is_file():raise FileNotFoundError(a.runtime)
    if a.command in ('report','e6'):
        _,valid,tests=panels(data_location(a.data_dir,runtime_path=rtpath),spec)
        if a.command=='e6':
            from . import paper_e6
            rt=None
            if a.gpu is not None:
                rt=runtime(a)
                preflight(rt,a.model,root,lock)
            return paper_e6.run(root,a.campaign,lock,valid,tests,rt)
        from .paper_reports import build
        return build(root,a.campaign,lock,tests,valid=valid)
    if not a.model:raise ValueError('Supply --model')
    method=a.command if a.command in METHODS else a.method or 'tree'
    row=_tree_row(a) if method=='tree' else resolve_config(a.model,method,a.feature,a.depth)
    if a.command=='select':
        valid=panels(data_location(a.data_dir,runtime_path=rtpath),spec)[1]
        return validate_receipts(root,row,valid,lock,a.campaign)
    if a.command=='fit':
        from .paper_tree import fit
        train=panels(data_location(a.data_dir,runtime_path=rtpath),spec)[0]
        cd=controller(root,row)
        fit(matrix_path(root,row['train_archive']),cd/'fit',depth=a.depth,family=a.feature,model_key=a.model,
            revision=PAPER_MODELS[a.model]['revision'],expected_ids=[q['question_id'] for q in train],expected_panel=train,release_digest=lock,campaign_id=a.campaign,campaign_root=root)
        return dict(fit=str(cd/'fit'))
    rt=runtime(a)
    train,valid,tests=panels(data_location(a.data_dir,runtime_path=rtpath,runtime=rt),spec)
    env=preflight(rt,a.model,root,lock)
    if a.command=='doctor':return dict(environment=env,model=a.model,release_digest=lock,trains=len(train),valid=len(valid),test=len(tests))
    if a.command=='fidelity':
        from .paper_fidelity_receipt import ensure_fidelity
        return ensure_fidelity(root,rt,a.model,row['method'],lock)
    def attest():
        if row['method'] in ('Vanilla','NoThinking','TALE-EP','DEER','CGRS'):
            from .paper_fidelity_receipt import ensure_fidelity
            ensure_fidelity(root,rt,a.model,row['method'],lock)
    already_frozen=a.command=='tree' and (controller(root,row)/'fit'/'selected.json').exists()
    if a.command in ('tree','collect','validate') and not a.test_only and not already_frozen:
        from .paper_tree import collect,fit
        cd=controller(root,row); col=matrix_path(root,row['train_archive'])
        # Fitting verifies the physical inputs. Validation verifies the sealed fit.
        # A resume or a new feature arm need not rescan the same carriers first.
        needs_fit=a.command=='tree' and not (cd/'fit'/'models.json').is_file()
        if a.command=='collect' or (needs_fit and any(not (col/f'{i:04d}'/'result.json').is_file() for i in range(len(train)))):
            cfg=paper_config(rt,a.model,'collect_ratio06_b16384')
            cfg['collection']['depth']=int(col.name[1:])
            profile=dict(cfg['source'],hidden_size=PAPER_MODELS[a.model]['hidden_size'],template_sha256=PAPER_MODELS[a.model]['template_sha256'])
            indices=None
            if a.command=='collect' and (a.shard is not None or a.shards):
                indices=[i for _, group in blocks(list(range(len(train))),a.shards or a.shard) for i in group]
            if indices==[]:raise ValueError('Invalid collection shard')
            collect(rt,col,train,model_key=a.model,depth=cfg['collection']['depth'],profile=profile,
                    campaign_root=root,campaign_id=a.campaign,release_digest=lock,
                    encode_prompt=lambda tok,q:encode(tok,cfg,q['question']),indices=indices,batch_size=a.batch_size or 8)
            if a.command=='collect':return dict(archive=str(col))
        if needs_fit:
            fit(col,cd/'fit',depth=a.depth,family=a.feature,model_key=a.model,revision=rt['revision'],
                expected_ids=[q['question_id'] for q in train],expected_panel=train,release_digest=lock,campaign_id=a.campaign,campaign_root=root)
        if a.command=='validate' or (a.command=='tree' and not (cd/'fit'/'selected.json').exists()):
            attest()
            generate_cells(a,root,row,lock,rt,valid,tests,validation=True,all_options=a.command=='tree')
            if a.command=='validate' and any(x is not None for x in (a.shard,a.shards,a.epoch,a.repeat)):
                return dict(validation=str(cd/'validation'),next='select after three repeats of all candidates')
            validate_receipts(root,row,valid,lock,a.campaign)
            if a.command=='validate':return dict(selected=str(cd/'fit'/'selected.json'))
    if a.command in METHODS:
        attest()
        generate_cells(a,root,row,lock,rt,valid,tests)
        return dict(test=str(matrix_path(root,row['output_dir'])))
    if a.command=='e5':
        from .paper_audits import run_e5
        winner=selected(root,row,lock,a.campaign,valid)
        ck=controller(root,row)/'fit'/winner['file']
        return run_e5(root,a.model,a.campaign,lock,tests,rt,ck,winner['sha256'],a.batch_size or 8)
    raise ValueError(a.command)


def main(argv=None):
    p=options();args=sys.argv[1:] if argv is None else list(argv);a=p.parse_args(args)
    if any(v is not None for v in (a.review_id,a.correct,a.reason)) and a.command!='review':
        p.error('Use review for review decisions')
    if a.method and a.command not in ('plan','fidelity'):p.error('--method is only used by plan or fidelity')
    if a.method and a.command=='plan' and not a.model:p.error('Choose a model for a method-specific plan')
    if a.command=='fidelity' and a.method not in ('vanilla','nothinking','tale','deer','cgrs'):p.error('Choose one of five baselines with --method')
    # Reject obsolete action jobs before starting a background worker or touching a campaign.
    method = a.method if a.command == 'plan' else a.command
    if a.e4 and (method not in ('tree','collect','fit','validate','select') or not a.model):
        p.error('--e4 requires a tree configuration and --model (use --method tree for plan)')
    if a.e4 or (a.depth!=3 and method in ('tree','collect','fit','validate','select')):
        try:
            _tree_row(a)
        except ValueError as exc:
            p.error(str(exc))
    if method in ('as', 'random'):
        try:
            resolve_config(a.model, method)
        except ValueError as exc:
            p.error(str(exc))
    if a.command=='e5' and a.model not in E5_MODELS:
        p.error('E5 requires one of: '+', '.join(E5_MODELS))
    if a.command=='e6':
        if a.model not in (None,E6_MODEL) or a.batch_size not in (None,1):
            p.error(f'E6 requires {E6_MODEL} and concurrency 1')
        a.model=E6_MODEL
        if a.gpu == '' or (a.background and a.gpu is None):
            p.error('Supply --gpu ID for an E6 run, or omit both --gpu and --background for verification')
    if a.command not in METHODS+('collect','validate') and (a.shard is not None or a.shards):p.error('This stage does not accept shards')
    if a.command not in METHODS and a.dataset:p.error('Dataset selection applies to online tests')
    if a.command not in METHODS+('validate',) and a.repeat:p.error('Invalid stage for --repeat')
    if a.command not in ('tree','collect','fit','validate','select','plan') and (a.depth!=3 or a.feature!='full_hidden'):
        p.error('Only tree configurations accept training depth or feature changes')
    if a.shard is not None or a.shards:
        requested = a.shards or (a.shard,)
        limit = {'collect':500,'validate':100}.get(a.command, SIZES.get(a.dataset, min(SIZES.values())))
        if min(requested)<0 or max(requested)*25 >= limit:
            p.error('Shard outside selected panel. Set --dataset for dataset-specific shard numbers.')
    if a.background:
        if a.command not in METHODS+('collect','validate','e5','e6','fit'):p.error('Background is for long-running experiments')
        import datetime
        logs=a.workspace.resolve()/'logs'/'paper'/campaign_root(a.workspace,a.campaign).name
        logs.mkdir(parents=True,exist_ok=True)
        stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        log=logs/f'{stamp}_{a.model or "missing-model"}_{a.command}.log'
        env={**os.environ,'PYTHONUNBUFFERED':'1'}
        with log.open('xb') as fd:
            proc=subprocess.Popen([sys.executable,str(ROOT/'paper.py'),*[x for x in args if x!='--background']],
                env=env,stdin=subprocess.DEVNULL,stdout=fd,stderr=subprocess.STDOUT,start_new_session=True)
        print(json.dumps(dict(pid=proc.pid,log=str(log)),ensure_ascii=False));return
    if a.batch_size is not None and a.batch_size<1 or a.shard is not None and a.shard<0:p.error('Invalid concurrency or shard')
    if a.test_only and a.command!='tree' or a.epoch and a.command!='validate':p.error('Invalid stage option')
    result=run(a)
    print(json.dumps(result,ensure_ascii=False,indent=2,default=str))

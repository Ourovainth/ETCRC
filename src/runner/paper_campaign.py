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
from .paper_cells import run_shard,validated_grades
from .paper_store import (campaign_root,contract,csv_rows,digest,file_hash,json_rows,matrix_path,
                         once,put,read,release,resolve_config,select_candidate,verify_weights)
from .profiles import PAPER_DIR,PAPER_MODELS,ROOT,paper_config

METHODS=('tree','vanilla','as','random','nothinking','tale','deer','cgrs')
TOOLS=('plan','doctor','collect','fit','validate','select','e5','e6','status','report','export','import','fidelity')
FAMILIES=('full_hidden','cheap','pca32_hidden','pca32_hidden_plus_cheap')
SIZES={'MATH500':500,'AMC23':40,'AIME24':30,'AIME25':30,'GPQA_D':198}


def options():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=METHODS+TOOLS)
    p.add_argument('--model',choices=tuple(PAPER_MODELS))
    p.add_argument('--workspace',type=Path,default=Path(os.getenv('ETCRC_WORKSPACE',ROOT)))
    p.add_argument('--campaign',default=os.getenv('ETCRC_CAMPAIGN','paper01'))
    p.add_argument('--runtime',type=Path);p.add_argument('--model-dir',type=Path)
    p.add_argument('--data-dir',type=Path);p.add_argument('--gpu',help='one physical GPU')
    p.add_argument('--memory',type=float,help='fraction of total device memory')
    p.add_argument('--batch-size',type=int,help='number of questions in flight')
    p.add_argument('--feature',choices=FAMILIES,default='full_hidden')
    p.add_argument('--depth',type=int,choices=(1,2,3,4),default=3)
    p.add_argument('--repeat',type=int,choices=range(1,5))
    p.add_argument('--dataset',choices=tuple(SIZES))
    p.add_argument('--shard',type=int,help='zero-based, 25 questions per shard')
    p.add_argument('--test-only',action='store_true',help='tree: require a previously selected controller')
    p.add_argument('--epoch',type=int,choices=(40,160,600),help='validate one candidate')
    p.add_argument('--method',choices=METHODS,help='plan, fidelity or E6 method')
    p.add_argument('--load',type=int,choices=(1,8),help='E6 concurrency')
    p.add_argument('--parquet-dir',type=Path)
    p.add_argument('--background',action='store_true',help='detach worker and write a persistent log')
    p.add_argument('--bundle',type=Path);p.add_argument('--include',action='append',help='export subtree relative to campaign')
    return p


def panels(data,spec):
    from collections import Counter
    paths=[Path(data)/s for s in ('collection.jsonl','evaluation.jsonl')]
    if [file_hash(p) for p in paths]!=[spec['panels'][k+'_sha256'] for k in ('collection','evaluation')]:
        raise ValueError('Wrong question panel bytes')
    c,e=[json_rows(p) for p in paths]
    train=[x for x in c if x['partition']=='train']
    valid=[dict(x,dataset='math') for x in c if x['partition']=='validation']
    aliases=spec['dataset_aliases']
    if (len(c)!=600 or len(train)!=500 or len(valid)!=100 or len({x['group_id'] for x in c})!=600 or
        len({x['question_id'] for x in c+e})!=len(c)+len(e) or Counter(aliases[x['dataset']] for x in e)!=SIZES):
        raise ValueError('Question partition, uniqueness or panel sizes changed')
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
    science=ROOT/'.venv-collect/bin/python'
    if science.exists():os.environ.setdefault('ETCRC_SCIENCE_PY',str(science))
    return rt


def environment(rt):
    pkgs={}
    for k in ('numpy','torch','vllm','transformers','safetensors','sympy','math-verify','tokenizers'):
        try:pkgs[k]=importlib.metadata.version(k)
        except importlib.metadata.PackageNotFoundError:pass
    nvidia=subprocess.run(['nvidia-smi','-i',rt['gpu'],'--query-gpu=uuid,name,driver_version,memory.total',
                           '--format=csv,noheader'],capture_output=True,text=True,check=True)
    return dict(host=socket.gethostname(),python=platform.python_version(),packages=pkgs,
                gpu=nvidia.stdout.strip(),utilization=rt['gpu_memory_utilization'],tp=1)


def preflight(rt,key,root,release_id):
    from transformers import AutoTokenizer
    cfg=paper_config(rt,key)
    verify_weights(rt,key,root.parent.parent.parent/'.cache'/'etcrc-weight-verification')
    tok=AutoTokenizer.from_pretrained(rt['model_path'],local_files_only=True)
    check_model(Path(rt['model_path']),cfg,tok)
    ids=encode(tok,cfg,'Calculate 2 + 2.')
    env=environment(rt)
    required={'vllm':'0.10.2','torch':'2.8.0','transformers':'4.55.4','numpy':'2.2.6'}
    mismatch={k:(env['packages'].get(k),v) for k,v in required.items()
              if env['packages'].get(k,'').split('+')[0]!=v}
    if mismatch:raise ValueError(f'Runtime differs from evaluation lock: {mismatch}')
    evidence=dict(environment=env,release=release_id,model=key,revision=rt['revision'],smoke_prompt_ids=ids)
    once(root/'release'/'hosts'/digest(evidence)/'environment.json',evidence)
    return env


def blocks(questions,index=None):
    ids=range((len(questions)+24)//25)
    if index is not None:
        if index not in ids:raise ValueError(f'No shard {index} in {len(questions)} questions')
        ids=[index]
    for i in ids:yield i,questions[25*i:25*i+25]


def ident(lock,campaign,row,stage,dataset,repeat,qs,ck=None):
    digest_cfg=digest([lock,row['config_id'],stage,ck,repeat])
    return dict(campaign=campaign,release_digest=lock,stage=stage,profile='eval_ratio06_b16384',
                config_id=row['config_id'],config_digest=digest_cfg,model_key=row['model_key'],dataset=dataset,
                repeat=repeat,engine_seed=2026103004+repeat,panel_digest=digest([q['question_id'] for q in qs]),
                checkpoint_sha256=ck)


def test_folder(root,row,dataset,repeat):
    return matrix_path(root,row['cell_path']).parent.parent/dataset/f'r{repeat:02d}'


def controller(root,row):
    if not row['controller_dir']:raise ValueError('This method has no controller')
    return matrix_path(root,row['controller_dir'])


def candidates(cdir):
    folder=cdir/'fit'
    fit=read(folder/'models.json')
    if file_hash(folder/fit['prep_file'])!=fit['prep_sha256']:raise ValueError('Invalid normalization data')
    if file_hash(folder/'training.json')!=fit['training_sha256']:raise ValueError('Invalid training record')
    for c in fit['models']:
        if file_hash(folder/c['file'])!=c['sha256']:raise ValueError('Changed candidate')
    return fit['models']


def selected(cdir,release_id):
    sel=read(cdir/'fit'/'selected.json')
    if sel['release_digest']!=release_id or sel['checkpoint'] not in candidates(cdir):raise ValueError('Changed selected controller')
    return sel['checkpoint']


def validate_receipts(root,row,valid,lock,campaign):
    cd=controller(root,row);cs=candidates(cd);evidence={}
    all_rows={}
    for c in cs:
        graded=[]
        for r in range(1,5):
            v=cd/'validation'/c['name']/f'r{r:02d}'
            graded+=validated_grades(v,valid,ident(lock,campaign,row,'validation','MATH_validation',r,valid,c['sha256']))
            for i,_ in blocks(valid):
                f=v/'shards'/f's{i:04d}'/'COMPLETE.json';evidence[str(f.relative_to(root))]=file_hash(f)
        all_rows[c['epoch']]=graded
    selection=select_candidate(cs,all_rows,[q['question_id'] for q in valid])
    once(cd/'fit'/'selected.json',dict(selection,release_digest=lock,validation_seals=evidence))
    return selection


def generate_cells(a,root,row,lock,rt,valid,tests,validation=False,all_options=False):
    from .paper_online import Online
    from .paper_grade import Grader
    aliases=contract()['dataset_aliases']
    cd=controller(root,row) if row['method']=='ETCRC' else None
    if validation:
        cs=candidates(cd)
        if a.epoch and not all_options:cs=[c for c in cs if c['epoch']==a.epoch]
    else:cs=[selected(cd,lock) if cd else None]
    loops=range(1,5) if all_options or a.repeat is None else [a.repeat]
    n=a.batch_size or (4 if row['method'] in ('DEER','CGRS') else 8)
    for repeat in loops:
        with ExitStack() as stack:
            grader=stack.enter_context(Grader());eng=None
            for c in cs:
                cfile=str(cd/'fit'/c['file']) if c else None
                datasets=['MATH_validation'] if validation else ([a.dataset] if a.dataset else SIZES.keys())
                for ds in datasets:
                    qs=valid if validation else [q for q in tests if aliases[q['dataset']]==ds]
                    stage='validation' if validation else row['experiment_owner']
                    cell=(cd/'validation'/c['name']/f'r{repeat:02d}') if validation else test_folder(root,row,ds,repeat)
                    key=ident(lock,a.campaign,row,stage,ds,repeat,qs,c['sha256'] if c else None)
                    def generate(todo):
                        nonlocal eng
                        if eng is None:
                            eng=stack.enter_context(Online(rt,a.model,concurrency=n,seed=2026103004+repeat))
                        yield from eng.run(row['method'],todo,stage=stage,repeat=repeat,checkpoint=cfile)
                    for i,b in blocks(qs,None if all_options else a.shard):
                        run_shard(cell/'shards'/f's{i:04d}',key,i,b,generate,grader)
                        print(f'{stage} {row["config_id"]} {ds} r{repeat:02d} s{i:04d} sealed',flush=True)


def run(a):
    spec=contract();root=campaign_root(a.workspace,a.campaign)
    if a.command in ('plan','status'):
        rows=csv_rows('RUN_MATRIX.csv')
        if a.model:rows=[r for r in rows if r['model_key']==a.model]
        if a.method:rows=[resolve_config(a.model,a.method,a.feature,a.depth)] if a.model else rows
        return dict(campaign=str(root),expected=spec['expected'],models=list(PAPER_MODELS),
                    configs=[dict(id=r['config_id'],owner=r['experiment_owner'],path=str(matrix_path(root,r['output_dir']))) for r in rows],
                    complete_test_shards=sum(1 for f in root.glob('E*/*/*/test/*/*/shards/*/COMPLETE.json')),
                    source='on-disk receipt count; report verifies contents') if a.command=='plan' else dict(
                    campaign=str(root),complete_test_shards=sum(1 for _ in root.glob('E*/*/*/test/*/*/shards/*/COMPLETE.json')),
                    selected=len(list(root.glob('controllers/*/*/fit/selected.json'))),expected=spec['expected'])
    lock=release(root)
    if a.command in ('export','import'):
        from .paper_transfer import export_bundle,import_bundle
        if not a.bundle:raise ValueError('Supply --bundle')
        args=dict(release_digest=lock,campaign_id=a.campaign)
        if a.command=='import':return import_bundle(a.bundle,root,**args)
        if not a.include:raise ValueError('Supply one or more --include campaign-relative paths')
        return export_bundle(root,a.bundle,a.include,**args)
    if a.command=='report':
        from .paper_reports import build
        return build(root,a.campaign,lock,panels(a.data_dir or ROOT/'data',spec)[2])
    if not a.model:raise ValueError('Supply --model')
    method=a.command if a.command in METHODS else a.method or 'tree'
    row=resolve_config(a.model,method,a.feature,a.depth)
    if a.command=='select':
        valid=panels(a.data_dir or ROOT/'data',spec)[1]
        return validate_receipts(root,row,valid,lock,a.campaign)
    if a.command=='fit':
        from .paper_tree import fit
        train=panels(a.data_dir or ROOT/'data',spec)[0]
        cd=controller(root,row)
        fit(matrix_path(root,row['train_archive']),cd/'fit',depth=a.depth,family=a.feature,model_key=a.model,
            revision=PAPER_MODELS[a.model]['revision'],expected_ids=[q['question_id'] for q in train])
        return dict(fit=str(cd/'fit'))
    rt=runtime(a)
    train,valid,tests=panels(a.data_dir or ROOT/rt.get('data_dir','data'),spec)
    env=preflight(rt,a.model,root,lock)
    if a.command=='doctor':return dict(environment=env,model=a.model,release_digest=lock,trains=len(train),valid=len(valid),test=len(tests))
    if a.command=='fidelity':
        from .paper_fidelity import report
        return report(rt,a.model,row['method'],root/'release'/'fidelity')
    def attest():
        if row['method'] in ('Vanilla','NoThinking','TALE-EP','DEER','CGRS'):
            from .paper_fidelity import report
            report(rt,a.model,row['method'],root/'release'/'fidelity')
    already_frozen=a.command=='tree' and (controller(root,row)/'fit'/'selected.json').exists()
    if a.command in ('tree','collect','validate') and not a.test_only and not already_frozen:
        from .paper_tree import collect,fit
        cd=controller(root,row); col=matrix_path(root,row['train_archive'])
        if a.command in ('tree','collect'):
            cfg=paper_config(rt,a.model,'collect_natural_b16384')
            profile=dict(cfg['source'],hidden_size=PAPER_MODELS[a.model]['hidden_size'],template_sha256=PAPER_MODELS[a.model]['template_sha256'])
            indices=None if a.command=='tree' or a.shard is None else list(range(len(train)))[a.shard*25:a.shard*25+25]
            if indices==[]:raise ValueError('Invalid collection shard')
            collect(rt,col,train,model_key=a.model,depth=int(col.name[1:]),profile=profile,
                    encode_prompt=lambda tok,q:encode(tok,cfg,q['question']),indices=indices,batch_size=a.batch_size or 8)
            if a.command=='collect':return dict(archive=str(col))
        if a.command in ('tree','fit'):
            fit(col,cd/'fit',depth=a.depth,family=a.feature,model_key=a.model,revision=rt['revision'],
                expected_ids=[q['question_id'] for q in train])
            if a.command=='fit':return dict(fit=str(cd/'fit'))
        if a.command=='validate' or (a.command=='tree' and not (cd/'fit'/'selected.json').exists()):
            attest()
            generate_cells(a,root,row,lock,rt,valid,tests,validation=True,all_options=a.command=='tree')
            if a.command=='validate' and any(x is not None for x in (a.shard,a.epoch,a.repeat)):
                return dict(validation=str(cd/'validation'),next='select after four repeats of all candidates')
            validate_receipts(root,row,valid,lock,a.campaign)
            if a.command=='validate':return dict(selected=str(cd/'fit'/'selected.json'))
    if a.command in METHODS:
        attest()
        generate_cells(a,root,row,lock,rt,valid,tests)
        return dict(test=str(matrix_path(root,row['output_dir'])))
    if a.command in ('e5','e6'):
        from .paper_audits import E5Backend,E6Backend,load_e5_pool,load_e6_panel,method_order,run_e5,run_e6
        identity=dict(release_digest=lock,campaign=a.campaign)
        def frozen():
            c=controller(root,resolve_config(a.model,'tree'));result=selected(c,lock)
            return str(c/'fit'/result['file']),result['sha256']
        seeds=spec['repeats']['engine_seeds']
        if a.command=='e5':
            if a.model not in ('qwen3-8b','deepseek-r1-distill-llama-8b'):raise ValueError('Model not in E5 panel')
            from .paper_grade import Grader
            parquet=a.parquet_dir or Path(rt.get('source_dir',ROOT/'.cache'/'sources'))
            pool=load_e5_pool(PAPER_DIR,parquet);ck,h=frozen()
            cfg=paper_config(rt,a.model,'collect_natural_b16384')
            eng=E5Backend(rt,cfg,root/'E5_score'/a.model,ck,a.batch_size or 8,lambda tok,q:encode(tok,cfg,q['question']))
            with Grader() as g:return run_e5(root,a.model,pool,eng,grade=g,repeat_seeds=seeds,identity=dict(identity,checkpoint_sha256=h))
        panel=load_e6_panel(PAPER_DIR,tests);done=[]
        for r in ([a.repeat] if a.repeat else range(1,5)):
            for load in ([a.load] if a.load else (1,8)):
                for m in method_order(r):
                    if a.method and m!=row['method']:continue
                    if m!='ETCRC':
                        from .paper_fidelity import report
                        report(rt,a.model,m,root/'release'/'fidelity')
                    ck,h=frozen() if m=='ETCRC' else (None,None)
                    run_e6(root,a.model,m,load,r,panel,E6Backend(rt,a.model,ck),seed=seeds[r-1],
                           hardware=env,identity=dict(identity,checkpoint_sha256=h))
                    done.append([m,load,r])
        return dict(blocks=done)
    raise ValueError(a.command)


def main(argv=None):
    p=options();args=sys.argv[1:] if argv is None else list(argv);a=p.parse_args(args)
    if a.method and a.command not in ('plan','fidelity','e6'):p.error('--method is only used by plan, fidelity or e6')
    if a.method and a.command=='plan' and not a.model:p.error('Choose a model for a method-specific plan')
    if a.command=='fidelity' and a.method not in ('vanilla','nothinking','tale','deer','cgrs'):p.error('Choose one of five baselines with --method')
    if a.command=='e6' and a.method in ('random','as'):p.error('AS and Random are not E6 methods')
    if a.command not in METHODS+('collect','validate') and a.shard is not None:p.error('This stage does not accept --shard')
    if a.command not in METHODS and a.dataset:p.error('Dataset selection applies to online tests')
    if a.command not in METHODS+('validate','e6') and a.repeat:p.error('Invalid stage for --repeat')
    if a.command not in ('tree','collect','fit','validate','select','plan') and (a.depth!=3 or a.feature!='full_hidden'):
        p.error('Only tree configurations accept training depth or feature changes')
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

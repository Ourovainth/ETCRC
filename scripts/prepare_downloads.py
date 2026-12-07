"""Reconstruct the exact local panels from pinned upstream files."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import urllib.request
import urllib.error
import shutil
import time

from runner.profiles import MODELS, runtime_path, resolve_runtime
from runner.cli import ROOT, load, write
from treecore.evaluation import last_boxed


def prepare_data(cache, target):
    import pyarrow.parquet as pq
    spec=load(ROOT/'configs/data_sources.json')
    hashes=load(ROOT/'configs/panels.json')
    cache.mkdir(parents=True,exist_ok=True);target.mkdir(parents=True,exist_ok=True)
    if all((target/f).exists() and hashlib.sha256((target/f).read_bytes()).hexdigest()==h for f,h in hashes.items()):return
    sources={}
    for name,s in spec['sources'].items():
        p=cache/name
        if not p.exists(): 
            tmp=p.with_suffix('.download')
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(s['url'],timeout=90) as response,tmp.open('wb') as stream:
                        shutil.copyfileobj(response,stream)
                    break
                except (urllib.error.URLError,TimeoutError,ConnectionError):
                    if attempt==2:raise
                    time.sleep(2**attempt)
            if hashlib.sha256(tmp.read_bytes()).hexdigest()!=s['sha256']:raise ValueError('Upstream file differs: '+name)
            tmp.replace(p)
        if hashlib.sha256(p.read_bytes()).hexdigest()!=s['sha256']:raise ValueError('Bad source: '+name)
        sources[name]=pq.read_table(p).to_pylist() if name.endswith('.parquet') else list(map(json.loads,p.open()))
    for stage,items in spec['rows'].items():
        lines=[]
        for name,index,meta in items:
            x=sources[name][index]
            if stage=='collection':
                q=dict(question_id=meta['question_id'],group_id=meta['group_id'],partition=meta['partition'],
                       reference=last_boxed(x['solution']),question=x['problem'],difficulty_level=meta['difficulty_level'])
            else:q=dict(question_id=meta['question_id'],question=x['problem'],reference=str(x['answer']),dataset=meta['dataset'])
            lines.append(json.dumps(q,ensure_ascii=False)+'\n')
        data=''.join(lines).encode()
        f=target/(stage+'.jsonl')
        if hashlib.sha256(data).hexdigest()!=hashes[f.name]:raise ValueError('Panel reconstruction differs: '+stage)
        tmp=f.with_suffix('.tmp');tmp.write_bytes(data);tmp.replace(f)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data-only',action='store_true');p.add_argument('--model',choices=MODELS);args=p.parse_args()
    dest=runtime_path(args.model) if args.model else ROOT/'configs/runtime.local.json'
    rt=load(dest if dest.exists() else ROOT/'configs/runtime.example.json')
    prepare_data(ROOT/'.cache/sources',ROOT/rt['data_dir'])
    if args.model and dest.exists():
        resolve_runtime(rt,args.model)
    if not args.data_only and not dest.exists():
        from huggingface_hub import snapshot_download
        profile=MODELS[args.model or 'qwen3-8b']
        model=profile['repo']
        revision=profile['revision']
        if args.model:
            rt['model_profile']=args.model
        elif os.getenv('ETCRC_REVISION'):
            from huggingface_hub import HfApi
            revision=HfApi().model_info(model,revision=os.environ['ETCRC_REVISION']).sha
        rt.update(model_path=snapshot_download(model,revision=revision),revision=revision,gpu=os.getenv('ETCRC_GPU','0'))
        write(dest,rt)

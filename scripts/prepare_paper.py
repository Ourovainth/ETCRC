"""Prepare release-locked paper assets without starting model inference."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import urllib.request

from runner.cli import ROOT
from runner.profiles import PAPER_DIR, PAPER_MODELS
from runner.paper_environment import ASSETS_FILE, data_location
from runner.paper_store import put


def read(path):
    return json.loads(Path(path).read_bytes())


def checksum(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def verify(path, digest):
    if not path.is_file() or checksum(path)!=digest:
        raise ValueError(f'Missing or changed frozen asset {path}')


def obtain(path,url,digest,offline):
    if path.exists() or offline:
        verify(path,digest)
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        temp=Path(f.name)
        try:
            with urllib.request.urlopen(url,timeout=90) as response:
                shutil.copyfileobj(response,f)
            f.flush()
            verify(temp,digest)
            os.replace(temp,path)
        finally:
            temp.unlink(missing_ok=True)


def prepare_evaluation(data, sources, inventory, cfg, offline, check):
    """Build only the frozen paper rows. Never fetch or overwrite historical panels."""
    from runner.paper_gpqa import retained_rows
    from runner.paper_store import atomic, json_rows
    rev = cfg['panels']['gpqa_options_revision']
    path = data/rev['legacy_evaluation_file']
    if not check and not path.exists():
        previous = data/'evaluation.jsonl'
        if previous.is_file():
            raw = retained_rows(previous, cfg['dataset_aliases'])
        else:
            loaded = {}
            lines = []
            for name, index, meta in inventory['rows']['evaluation']:
                if meta['dataset'] not in cfg['dataset_aliases']:
                    continue
                if name not in loaded:
                    item = inventory['sources'][name]
                    obtain(sources/name, item['url'], item['sha256'], offline)
                    loaded[name] = json_rows(sources/name)
                row = loaded[name][index]
                q = dict(question_id=meta['question_id'], question=row['problem'],
                         reference=str(row['answer']), dataset=meta['dataset'])
                lines.append(json.dumps(q, ensure_ascii=False)+'\n')
            raw = ''.join(lines).encode()
        if hashlib.sha256(raw).hexdigest() != rev['legacy_evaluation_sha256']:
            raise ValueError('Paper evaluation source differs from the frozen four benchmarks')
        atomic(path, raw)
    verify(path, rev['legacy_evaluation_sha256'])


def data_assets(data,sources,offline,check):
    cfg=read(PAPER_DIR/'protocol.json')
    for name,digest in cfg['artifacts'].items():
        verify(PAPER_DIR/name,digest)
    for key in ('e5_candidate_pool','e6_timing'):
        item=cfg['panels'][key]
        verify(PAPER_DIR/item['file'],item['sha256'])
    inventory=read(ROOT/'configs/data_sources.json')
    refs=inventory['sources']
    prepare_evaluation(data,sources,inventory,cfg,offline,check)
    from runner.paper_gpqa import materialize
    paper_panel=materialize(data,PAPER_DIR,cfg['panels'],check=check)
    from runner.paper_audits import verify_indices
    from runner.paper_store import json_rows
    from runner.paper_panels import materialize as split_math
    evaluation = json_rows(paper_panel)
    training = sorted(k for k in refs if k.endswith('.train.parquet'))
    if not check and not (data/cfg['panels']['collection_file']).exists():
        for name in training:
            obtain(sources/name, refs[name]['url'], refs[name]['sha256'], offline)
    panel = split_math(data, [sources/name for name in training], evaluation, cfg['panels'], check)
    verify_indices(evaluation,cfg)
    print(f'Verified {panel.name}, {paper_panel.name}, split disjointness and the E5/E6 indices. {data}')


def check_snapshot(path,profile):
    for name,digest in {**profile['metadata_sha256'],**profile['weight_sha256'],
                        'tokenizer.json':profile['tokenizer_sha256']}.items():
        verify(path/name,digest)
    shards=set(profile['weight_sha256'])
    if {p.name for p in path.glob('*.safetensors')}!=shards:
        raise ValueError('Unexpected model shard set')
    if len(shards)>1:
        mapping=read(path/'model.safetensors.index.json')['weight_map']
        if not mapping or set(mapping.values())!=shards: raise ValueError('Invalid model shard index')
        # Safetensors headers specify exact tensor names in each authenticated shard.
        actual={}
        for shard in shards:
            with (path/shard).open('rb') as f:
                size=int.from_bytes(f.read(8),'little')
                if not 0<size<100_000_000: raise ValueError('Invalid safetensors header')
                header=json.loads(f.read(size))
                for tensor in set(header)-{'__metadata__'}:
                    if tensor in actual: raise ValueError('Duplicate model tensor')
                    actual[tensor]=shard
        if actual!=mapping: raise ValueError('Model shard index differs from verified weights')
    cfg=read(path/'config.json')
    if (cfg['model_type'],cfg['hidden_size'],cfg['num_hidden_layers'],cfg['bos_token_id'])!=(
            profile['model_type'],profile['hidden_size'],profile['layers'],profile['bos_token_id']):
        raise ValueError('Wrong architecture')
    print(f'Verified {profile["repo"]}@{profile["revision"]}, including {len(shards)} full weight shard hashes.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',action='append',default=[],choices=sorted(PAPER_MODELS))
    p.add_argument('--all-models',action='store_true')
    p.add_argument('--data-only',action='store_true')
    p.add_argument('--offline',action='store_true')
    p.add_argument('--check-assets',action='store_true',help='verify existing files without downloads or writes')
    p.add_argument('--snapshot',action='append',default=[],metavar='MODEL=DIR')
    p.add_argument('--data-dir',type=Path)
    p.add_argument('--gpu',help='physical GPU index or UUID for setup and the saved runtime')
    p.add_argument('--source-dir',type=Path,default=ROOT/'.cache/sources')
    p.add_argument('--runtime-dir',type=Path,default=ROOT/'configs')
    args=p.parse_args()
    paths={}
    for spec in args.snapshot:
        key,sep,folder=spec.partition('=')
        if not sep or key not in PAPER_MODELS or not folder or key in paths: p.error('Invalid --snapshot MODEL=DIR')
        paths[key]=Path(folder).resolve()
    keys=list(PAPER_MODELS) if args.all_models else list(dict.fromkeys(args.model+list(paths)))
    if args.data_only and keys: p.error('--data-only and model selection are mutually exclusive')
    if not args.data_only and not keys: p.error('Select --model KEY, --all-models, or --data-only')
    if args.gpu is not None and (not args.gpu.strip() or ',' in args.gpu): p.error('Specify one GPU index or UUID')
    data,sources=data_location(args.data_dir,config_dir=args.runtime_dir),args.source_dir.resolve()
    data_assets(data,sources,args.offline,args.check_assets)
    if not args.check_assets:
        put(args.runtime_dir/ASSETS_FILE,{'data_dir':str(data)})
    for key in keys:
        profile=PAPER_MODELS[key]
        runtime=args.runtime_dir/f'runtime.paper.{key}.local.json'
        old=read(runtime) if runtime.is_file() else {}
        if old and (old.get('model_profile'),old.get('revision'))!=(key,profile['revision']):
            raise ValueError(f'Runtime identity changed in {runtime}')
        path=paths.get(key)
        if path is None and old.get('model_path') and Path(old['model_path']).is_dir():
            path=Path(old['model_path']).resolve()
        if path is None:
            from huggingface_hub import snapshot_download
            path=Path(snapshot_download(profile['repo'],revision=profile['revision'],
                      local_files_only=args.offline or args.check_assets,
                      allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.jinja']))
        check_snapshot(path,profile)
        if not args.check_assets:
            from transformers import AutoTokenizer
            from runner.profiles import paper_config
            from runner.cli import check_model
            rt={**old,'model_profile':key,'revision':profile['revision'],'model_path':str(path),
                'data_dir':str(data),'source_dir':str(sources),'gpu':args.gpu or os.getenv('ETCRC_GPU') or old.get('gpu','0'),
                'output_dir':old.get('output_dir','results/paper-v0.2'),
                'gpu_memory_utilization':old.get('gpu_memory_utilization',.85)}
            rt.pop('e5_parquet_dir',None)
            cfg=paper_config(rt,key)
            check_model(path,cfg,AutoTokenizer.from_pretrained(path,local_files_only=True))
            runtime.parent.mkdir(parents=True,exist_ok=True)
            temp=runtime.with_suffix('.tmp')
            temp.write_text(json.dumps(rt,indent=2)+'\n')
            temp.replace(runtime)
            print(runtime)


if __name__=='__main__':
    main()

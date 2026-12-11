"""Single-worker execution; multiple hosts/devices can use disjoint shards."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import importlib.metadata as packages
import json
import os
from pathlib import Path
import re
import sys
import time
import traceback
from .profiles import protocol

ROOT = Path(__file__).resolve().parents[2]


def load(path):
    return json.loads(path.read_text())


def digest(value):
    return hashlib.sha256(value).hexdigest()


def write(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temp.replace(path)


@contextmanager
def locked(path):
    with path.open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def panel(method, folder):
    name = 'collection.jsonl' if method == 'collect' else 'evaluation.jsonl'
    path = folder / name
    if digest(path.read_bytes()) != load(ROOT/'configs/panels.json')[name]:
        raise ValueError('Frozen question panel hash mismatch: '+str(path))
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def encode(tok, cfg, question):
    messages = [dict(role='system',content=cfg['prompt_system']),dict(role='user',content=question)]
    ids = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, enable_thinking=True)
    if not tok.decode(ids).endswith(('<|im_start|>assistant\n','<think>\n')) or len(ids)+cfg['formal_main_budget']>cfg['context']:
        raise ValueError('Unexpected thinking prefix or insufficient context')
    return ids


def check_model(path, cfg, tok):
    model = load(path/'config.json')
    profile=cfg.get('model_profile')
    if cfg.get('paper_version') == '0.2':
        if (model['model_type'],model['hidden_size'],model['num_hidden_layers'],model['bos_token_id']) != (
                profile['model_type'],profile['hidden_size'],profile['layers'],profile['bos_token_id']):
            raise ValueError('Architecture mismatch for paper profile')
        if not isinstance(tok.chat_template,str) or digest(tok.chat_template.encode()) != profile['template_sha256']:
            raise ValueError('Unexpected paper tokenizer chat template')
        for name, expected in {**profile['metadata_sha256'],'tokenizer.json':profile['tokenizer_sha256']}.items():
            if digest((path/name).read_bytes()) != expected:
                raise ValueError('Paper snapshot hash mismatch: '+name)
        for form, idx in {**cfg['sr18'],'</think>':cfg['source']['close_think_id']}.items():
            if tok.encode(form,add_special_tokens=False)!=[idx] or tok.decode([idx])!=form:
                raise ValueError('Paper token audit failed for '+repr(form))
        return
    layers=profile['layers'] if profile else 36
    if model['model_type']!='qwen3' or (model['hidden_size'],model['num_hidden_layers'])!=(cfg['training']['hidden_dimension'],layers):
        raise ValueError(f"Architecture mismatch for {cfg['model']}")
    if profile and (not isinstance(tok.chat_template,str) or digest(tok.chat_template.encode())!=profile['template_sha256']):
        raise ValueError('Unexpected tokenizer chat template')
    if profile and (model['bos_token_id']!=151643 or tok.encode('<think>',add_special_tokens=False)!=[151667]):
        raise ValueError('Unexpected Qwen3 BOS or opening think token')
    eos = load(path/'generation_config.json')['eos_token_id']
    if sorted(eos if isinstance(eos,list) else [eos])!=sorted(cfg['source']['eos_ids']):
        raise ValueError('Unexpected EOS IDs')
    for form, idx in {**cfg['sr18'],'</think>':cfg['source']['close_think_id']}.items():
        if tok.encode(form,add_special_tokens=False)!=[idx] or tok.decode([idx])!=form:
            raise ValueError('Token audit failed for '+repr(form))


def main(method):
    parser=argparse.ArgumentParser(description=f'ETCRC / {method}')
    parser.add_argument('--runtime',type=Path,default=ROOT/'configs/runtime.example.json')
    parser.add_argument('--check',action='store_true',help='Validate frozen protocol and panel without loading a model')
    parser.add_argument('--shards',type=int,default=1)
    parser.add_argument('--shard',type=int,default=0)
    parser.add_argument('--limit',type=int)
    parser.add_argument('--dataset',choices=['math','aime','aime25','amc','gpqa'])
    parser.add_argument('--partition',choices=['train','validation'],default='train')
    args=parser.parse_args()
    if not 0<=args.shard<args.shards or (args.limit is not None and args.limit<1):
        parser.error('Invalid shard or limit')
    if method=='collect' and args.dataset: parser.error('Use --partition for collection')
    rt=load(args.runtime);cfg=protocol(rt)
    if (cfg['think_ratio'],cfg['formal_main_budget'],cfg['context'])!=(.6,16384,32768):
        raise ValueError('Frozen budget protocol changed')
    rt['gpu']=os.environ.get('ETCRC_RUN_GPU',rt['gpu'])
    validation=os.environ.get('ETCRC_VALIDATION')=='1'
    rows=panel('collect' if validation else method,ROOT/rt['data_dir'])
    if validation:
        rows=[dict(q,dataset='math') for q in rows if q['partition']=='validation']
    chosen=[(i,q) for i,q in enumerate(rows) if i%args.shards==args.shard and
            (method!='collect' or q['partition']==args.partition) and
            (not args.dataset or q['dataset']==args.dataset)][:args.limit]
    if args.check:
        print(method,'panel OK;',len(chosen),'assigned; think boundary =',int(cfg['think_ratio']*cfg['formal_main_budget']))
        return
    path=Path(rt['model_path']).resolve()
    if not re.fullmatch('[0-9a-f]{40}',rt['revision']):
        raise ValueError('Supply the immutable model commit in runtime JSON')
    os.environ.update(CUDA_VISIBLE_DEVICES=str(rt['gpu']),HF_HUB_OFFLINE='1',VLLM_USE_V1='1',
        VLLM_NO_USAGE_STATS='1',NVIDIA_TF32_OVERRIDE='0',CUBLAS_WORKSPACE_CONFIG=':4096:8',
        ETCRC_PROTOCOL=json.dumps(cfg))
    import torch
    from transformers import AutoTokenizer
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(cfg['seed'])
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    check_model(path,cfg,tok)
    out=(ROOT/rt['output_dir']/method).resolve();out.mkdir(parents=True,exist_ok=True)
    if validation:
        out=out.parent/'validation'/os.environ['ETCRC_VARIANT']
        out.mkdir(parents=True,exist_ok=True)
    manifest=dict(protocol=cfg,model_revision=rt['revision'],model_config=digest((path/'config.json').read_bytes()),
        tokenizer=digest((path/'tokenizer.json').read_bytes()),panel_sha=load(ROOT/'configs/panels.json'),
        packages={k:packages.version(k) for k in (['torch','transformers','math-verify'] if method=='collect' else ['torch','transformers','vllm'])})
    if method in ('NoThinking','TALE'):
        manifest['prompt_baseline']=load(ROOT/'configs/prompt_baselines.json')[method]
    if method=='FullHiddenLinearTree':
        ck=Path(os.environ['ETCRC_CHECKPOINT'])
        manifest['actor']=[digest(ck.read_bytes()),digest((ck.parent/'prep.npz').read_bytes())]
        state = torch.load(ck, map_location='cpu', weights_only=True)
        if state['dimension'] != cfg['training']['hidden_dimension']:
            raise ValueError('Controller hidden width differs from selected model')
        if 'model_revision' in state and (state['model_revision'], state['model_repo'], state['prep_sha256']) != (
                rt['revision'], cfg['model'], manifest['actor'][1]):
            raise ValueError('Controller model revision or normalization mismatch')
    with locked(out/'run.lock'):
        from .profiles import execution_settings
        existing = load(out/'manifest.json') if (out/'manifest.json').exists() else None
        executor = execution_settings(rt, method, existing)
        if executor:
            manifest['executor'] = executor
        if (out/'manifest.json').exists() and load(out/'manifest.json')!=manifest:
            raise ValueError('Output already belongs to a different run')
        write(out/'manifest.json',manifest)
    write(out/f'worker-{time.time_ns()}.json',dict(runtime=rt,args=sys.argv,device=torch.cuda.get_device_name(0)))
    if all((out/f'{i:04}'/'result.json').is_file() for i,_ in chosen):
        print('All assigned questions already committed.',flush=True)
        return
    if executor:
        os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'
        if method == 'collect':
            import subprocess
            env = dict(os.environ, ETCRC_SCIENCE_PY=sys.executable)
            proc = subprocess.run([ROOT/'.venv-eval/bin/python', ROOT/'scripts/collect_continuous.py',
                                   args.runtime.resolve()], input=json.dumps([i for i,_ in chosen]),
                                  text=True, env=env)
            if proc.returncode:
                raise SystemExit(75 if proc.returncode == -9 else proc.returncode)
        elif method == 'FullHiddenLinearTree':
            from .batch_policy import run
            try:
                run(rt,cfg,chosen,out,tok,size=executor['batch_size'])
            except (torch.OutOfMemoryError, MemoryError):
                traceback.print_exc()
                raise SystemExit(75)
        else:
            from .batched_baselines import run
            run(method,rt,cfg,out,chosen,executor['batch_size'])
        return
    if method=='collect':
        from transformers import AutoModelForCausalLM
        from treecore.main_tree import MainTreeDecoder,QuestionTree
        model=AutoModelForCausalLM.from_pretrained(path,torch_dtype=torch.bfloat16,attn_implementation='eager',local_files_only=True).eval().to('cuda:0')
        decoder=MainTreeDecoder(out,model,tok,{**cfg['source'],'think_ratio':cfg['think_ratio']},lambda *x:None,
            budget=cfg['formal_main_budget'],bank_bytes=int(rt['ram_kv_gib']*2**30))
    else:
        from vllm import LLM
        from runner.paper import evaluate
        engine=LLM(model=str(path),dtype='bfloat16',max_model_len=cfg['context'],tensor_parallel_size=1,
            max_num_seqs=1,enable_chunked_prefill=True,max_num_batched_tokens=cfg['context'],enable_prefix_caching=False,
            enforce_eager=True,gpu_memory_utilization=rt['gpu_memory_utilization'],seed=cfg['seed'],
            generation_config='vllm',worker_extension_cls='runner.hook.AMCControls')
    for i,q in chosen:
        dest=out/f'{i:04}';dest.mkdir(exist_ok=True)
        with locked(dest/'task.lock'):
            if (dest/'result.json').exists():continue
            attempt=dest/f'attempt-{time.time_ns()}';attempt.mkdir()
            ids=encode(tok,cfg,q['question'])
            try:
                if method=='collect':
                    result=QuestionTree(out,dict(q,prompt_token_ids=ids),attempt,decoder,
                        depth=cfg['collection']['depth'],root_seed=cfg['collection']['root_seed']).collect()
                else:
                    result=evaluate(engine,tok,method,dict(q,qid=q['question_id'],prompt=ids),attempt)
                    result['visible']=tok.decode(tok.encode(result['text'],add_special_tokens=False),skip_special_tokens=True,clean_up_tokenization_spaces=False)
                write(dest/'result.json',dict(**result,attempt=attempt.name))
            except Exception:
                details=traceback.format_exc()
                (attempt/'error.log').write_text(details)
                if 'CUDA out of memory' in details or 'torch.OutOfMemoryError' in details:
                    print(details,file=sys.stderr,flush=True)
                    raise SystemExit(75)
                raise

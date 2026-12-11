"""Exercise real vLLM -> grading -> sealed shard -> import on two synthetic questions."""
import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'vendor')]

def main():
    from runner.profiles import PAPER_MODELS
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',choices=sorted(PAPER_MODELS),required=True)
    p.add_argument('--model-dir',type=Path,required=True)
    p.add_argument('--gpu',required=True);p.add_argument('--memory',type=float,required=True)
    p.add_argument('--kv-mib',type=int,default=None)
    args=p.parse_args()
    if ',' in args.gpu or not 0<args.memory<=1 or args.kv_mib is not None and args.kv_mib<=0:p.error('invalid resources')
    os.environ.update(CUDA_VISIBLE_DEVICES=args.gpu,VLLM_USE_V1='1',VLLM_NO_USAGE_STATS='1',VLLM_WORKER_MULTIPROC_METHOD='spawn',
                      HF_HUB_OFFLINE='1',NVIDIA_TF32_OVERRIDE='0',CUBLAS_WORKSPACE_CONFIG=':4096:8',
                      PYTHONPATH=os.pathsep.join(map(str,[ROOT/'src',ROOT/'vendor'])))
    from runner.paper_campaign import preflight,ident
    from runner.paper_online import Online
    from runner.paper_cells import run_shard,check_seal
    from runner.paper_grade import Grader
    from runner.paper_store import release,json_rows,resolve_config
    from runner.paper_transfer import import_bundle,export_bundle
    cfg=resolve_config(args.model,'nothinking')
    rt=dict(model_profile=args.model,model_path=str(args.model_dir.resolve()),revision=PAPER_MODELS[args.model]['revision'],
            gpu=args.gpu,gpu_memory_utilization=args.memory)
    if args.kv_mib:rt['kv_cache_memory_bytes']=args.kv_mib*2**20
    qs=[dict(question_id=f'synthetic-{i}',dataset='math',question=f'What is {i} plus 1?',reference=str(i+1)) for i in (1,2)]
    with TemporaryDirectory(prefix='etcrc-shard-acceptance-') as tmp:
        tmp=Path(tmp);root=tmp/'source'/'results'/'paper-v0.2'/'synthetic-only';received=tmp/'received';campaign='synthetic-only'
        lock=release(root);preflight(rt,args.model,root,lock)
        from runner.paper_fidelity_receipt import ensure_fidelity
        ensure_fidelity(root,rt,args.model,cfg['method'],lock)
        relative=f"E1_main/{args.model}/{cfg['config_id']}/test/synthetic/r01/shards/s0000"
        key=ident(lock,campaign,cfg,'E1','synthetic',1,qs)
        execution=dict(host_digest=rt['_host_digest'],command=list(sys.argv),concurrency=2,gpu=rt['gpu'],seed=2026103005)
        with Online(rt,args.model,concurrency=2) as eng,Grader() as grade:
            def generate(qs,sink): yield from eng.run('NoThinking',qs,stage='E1',repeat=1,call_observer=sink)
            run_shard(root/relative,key,0,qs,generate,grade,execution=execution)
        export_bundle(root,tmp/'bundle',[relative+'/COMPLETE.json'],release_digest=lock,campaign_id=campaign)
        import_bundle(tmp/'bundle',received,release_digest=lock,campaign_id=campaign)
        seal=check_seal(received/relative,key);executions=json_rows(received/relative/'executions.jsonl')
        grades=json_rows(received/relative/'grades.jsonl')
        assert seal['count']==2 and len(executions)==1 and executions[0]['finished_calls']==2 and executions[0]['unresolved_calls']==0
        assert executions[0]['generated_token_counts']['main']==sum(g['total_tokens'] for g in grades)
        assert len(seal['fidelity_file_sha256'])==2
        print(json.dumps(dict(status='PASS',synthetic_only=True,model=args.model,revision=rt['revision'],method='NoThinking',
                              imported_grades=[g['correct'] for g in grades],finished_calls=executions[0]['finished_calls'],
                              tokens=executions[0]['generated_token_counts'],validated_engine_receipts=len(seal['engine_file_sha256']),validated_fidelity_files=len(seal['fidelity_file_sha256']))))
if __name__=='__main__': main()

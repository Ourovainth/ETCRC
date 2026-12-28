"""Run an isolated tiny Qwen3 vLLM -> K4/K1 archive -> 600-epoch fit -> GPU Actor check.

Run with .venv-eval/bin/python scripts/check_paper_tree_gpu.py --gpu N.
Creates a local 1-layer deterministic fixture. Never uses a paper model, panel or results path.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def make_fixture(path):
    import torch
    from tokenizers import Tokenizer, AddedToken
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
    vocab=['unk','pad','spare','eos','</think>','Wait','But','Alternatively','Hmm','answer',
           'has_events','no_events','2 + 3 =','The opposite of cold is']+[f'w{i}' for i in range(14,32)]
    tok=PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel(dict(zip(vocab,range(32))),unk_token='unk')),
                                unk_token='unk',pad_token='pad',eos_token='eos')
    # Make the canonical answer handoff end in token 4 for this whitespace-free
    # toy tokenizer. The two preflight prompts must still be distinct tokens.
    tok.add_tokens([AddedToken('</think>', lstrip=True, rstrip=True, normalized=False)])
    if tok.encode('Wait\n</think>\n\n',add_special_tokens=False)[-1]!=4:
        raise ValueError('Toy answer prefill lost the close marker')
    cfg=Qwen3Config(vocab_size=32,hidden_size=128,intermediate_size=192,num_hidden_layers=1,
                    num_attention_heads=2,num_key_value_heads=1,head_dim=64,max_position_embeddings=32768,
                    tie_word_embeddings=False,bos_token_id=10,eos_token_id=3,pad_token_id=1)
    model=Qwen3ForCausalLM(cfg).eval()
    # Zero attention/MLP output. The residual is the last token's known unit embedding.
    with torch.no_grad():
        for v in model.parameters(): v.zero_()
        model.model.norm.weight.fill_(1)
        for i in range(32): model.model.embed_tokens.weight[i,i]=1
        for previous,nxt in [(10,5),(5,6),(6,7),(7,8),(8,4),(4,9),(9,3),(11,3)]:
            model.lm_head.weight[3,previous]=1
            model.lm_head.weight[nxt,previous]=4
    path.mkdir()
    model.to(torch.bfloat16).save_pretrained(path)
    tok.save_pretrained(path)


def check(base, memory):
    import numpy as np
    import torch
    from runner import paper_tree as pt
    from runner.policy import Actor
    from treecore.main_experiment import select_roots
    model=base/'fixture'
    make_fixture(model)
    root=base/'archive'
    profile=dict(trigger_ids=[5,6,7,8],close_think_id=4,eos_ids=[3],hidden_size=128,
                 template_sha256='synthetic-explicit-token-prefix')
    rt=dict(model_path=str(model),revision='isolated-synthetic-v1',gpu_memory_utilization=memory,kv_cache_memory_bytes=256*1024*1024)
    rows=[dict(question_id=key,group_id=key,reference='0',difficulty_level=1,partition='train') for key in ('trigger','silent')]
    from runner.paper_store import digest,put
    from runner.profiles import PAPER_MODELS
    # The isolated tokenizer/weights do not appear in the publication registry.
    PAPER_MODELS['synthetic']=dict(revision=rt['revision'],hidden_size=128)
    release=digest('isolated fixture')
    origin=dict(campaign_id='synthetic-smoke',release_digest=release,campaign_root=base)
    host=dict(model='synthetic',release=release,revision=rt['revision'],environment={'fixture':True})
    h=digest(host);host_dir=base/'release/hosts'/h
    put(host_dir/'environment.json',host)
    rt.update(_model_key='synthetic',_host_digest=h,_prefill_dir=str(host_dir/'prefill'))
    pt.collect(rt,root,rows,**origin,model_key='synthetic',depth=4,profile=profile,batch_size=2,
               encode_prompt=lambda tok,q:[10 if q['question_id']=='trigger' else 11])
    if pt.read(root/'0001/result.json')['cost']['roots']!=0:
        raise ValueError('Expected zero-root coverage')
    rec=pt.read(root/'0000/result.json')
    tree=pt.read(root/'0000'/rec['attempt']/'view.json')
    if list(root.rglob('raw_logits.f32.bin')) or any(f.get('logit_storage')!=pt.COMPACT_LOGITS for f in tree['features']):
        raise ValueError('Expected compact per-event statistics and no full-vocabulary files')
    trunk=next(c for c in tree['carriers'].values() if c['parent_carrier_id'] is None)
    if trunk['token_ids']!=[5,6,7,8,4,9,3]:
        raise ValueError(f'Unexpected real-vLLM toy trunk {trunk["token_ids"]}')
    roots,_=select_roots(trunk['events'],4,question_id='trigger',seed=pt.ROOT_SEED)
    if [r['step'] for r in roots]!=[r['step'] for r in tree['roots']]:
        raise ValueError('Root selection changed')
    shallow=pt.read(root/'views/k1/0000.json')
    for p in shallow['paths']:
        r=next(r for r in shallow['roots'] if r['root_id']==p['root_id'])
        expected=trunk['token_ids'] if p['actual_actions']=='A' else trunk['token_ids'][:r['step']]+[3,9,3]
        if tree['carriers'][p['carrier_id']]['token_ids']!=expected:
            raise ValueError('Shallow view did not finish the correct greedy tail')
    # Validate the normalized input of the *previous* token at each original trunk decision.
    for e in trunk['events']:
        obs=e['observation']
        h=np.fromfile(root/obs['hidden']['file'],dtype='<f4')
        i=e['step']; previous=10 if i==0 else trunk['token_ids'][i-1]
        if len(h)!=128 or not 11.<h[previous]<12. or np.count_nonzero(h)!=1:
            raise ValueError('Captured state does not equal the expected same-position LM head input')
        if obs['prediction_input_position']!=i or obs['predicted_token_position']!=i+1:
            raise ValueError('Wrong precommit alignment')
    out=base/'fit'
    result=pt.fit(root,out,depth=3,family='full_hidden',model_key='synthetic',revision=rt['revision'],
                  expected_questions=2,expected_ids=['trigger','silent'],**origin)
    if result['eligible_questions']!=1: raise ValueError('Incorrect eligible training population')
    h=np.fromfile(root/trunk['events'][0]['observation']['hidden']['file'],dtype='<f4')
    from runner.etcrc import features
    event=trunk['events'][0]
    gap=event['observation']['logit_features']['suppression_logit_gap']
    context=features(torch.tensor([event['step']]),torch.tensor([gap]),torch.zeros(1),
                     torch.tensor([[1.,0.,0.,0.]]))
    for candidate in result['models']:
        actor=Actor(out/candidate['file'])
        cpu=actor.predict(h,context=context[0])
        gpu=float(actor.to('cuda').predict_tensor(torch.from_numpy(h[None,:]).cuda(),context=context.cuda()).item())
        if abs(cpu-gpu)>1e-6: raise ValueError('CPU/GPU Actor probability mismatch')
    print(json.dumps(dict(status='PASS',fixture_only=True,physical_carriers=rec['cost']['physical_carriers'],
                          scored_hidden_width=len(h),root_count=result['roots'],leaf_count=result['leaves'],
                          epochs=[m['epoch'] for m in result['models']],cpu_score=cpu,gpu_score=gpu)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu',required=True,help='one CUDA device index or UUID')
    p.add_argument('--memory',type=float,default=.45,help='vLLM GPU memory fraction')
    p.add_argument('--keep',type=Path,help='create a NEW directory for inspection')
    args=p.parse_args()
    if not 0<args.memory<=1 or ',' in args.gpu: p.error('Invalid single-GPU setting')
    os.environ.update(CUDA_VISIBLE_DEVICES=args.gpu,VLLM_USE_V1='1',VLLM_NO_USAGE_STATS='1',
                      VLLM_WORKER_MULTIPROC_METHOD='spawn',HF_HUB_OFFLINE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    os.environ['PYTHONPATH']=os.pathsep.join([str(ROOT/'src'),str(ROOT/'vendor'),os.getenv('PYTHONPATH','')])
    if args.keep:
        args.keep.mkdir(parents=True,exist_ok=False)
        check(args.keep.resolve(),args.memory)
    else:
        with tempfile.TemporaryDirectory(prefix='etcrc-paper-tree-smoke-') as td:
            check(Path(td),args.memory)


if __name__=='__main__':
    main()

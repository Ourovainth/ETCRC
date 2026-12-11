"""One-token head alignment checks for each fresh TP=1 paper engine."""
from pathlib import Path
import uuid
import time
import tempfile

from .paper_store import digest,once


def capture(worker,model,hidden,logits):
    import torch
    runner=worker.model_runner
    ids=runner.input_batch.req_ids
    if not ids or 'paper_prefill' not in runner.requests[ids[0]].sampling_params.extra_args:
        return False
    if len(ids)!=len(hidden) or len(ids)!=len(logits):
        raise ValueError('Unexpected acceptance prefill layout')
    tags=[runner.requests[r].sampling_params.extra_args['paper_prefill'] for r in ids]
    # Use the live dense unsharded LM head, independent of compute_logits.
    from .paper_numerics import check_raw_logits
    check_raw_logits(logits)
    projected=torch.nn.functional.linear(hidden,model.lm_head.weight,getattr(model.lm_head,'bias',None))
    projected=projected[:,:logits.shape[-1]]
    torch.testing.assert_close(projected.float(),logits.float(),atol=.25,rtol=.02)
    for i,(rid,tag) in enumerate(zip(ids,tags)):
        if tag in worker.paper_prefills:raise ValueError('Duplicate acceptance capture')
        worker.paper_prefills[tag]=dict(prompt=list(runner.requests[rid].prompt_token_ids),
            batch=list(tags),hidden=hidden[i].float().tolist(),raw=int(logits[i].argmax()),
            projected=int(projected[i].argmax()),max_logit_error=float((projected[i].float()-logits[i].float()).abs().max()))
    # The asynchronous core may dispatch the first of two submissions immediately.
    # Hold the second solo forward only while the frontend enqueues the two batch probes.
    gate=runner.requests[ids[0]].sampling_params.extra_args.get('prefill_gate')
    if gate:
        _gate_path(gate,'ready').touch()
        _await_file(_gate_path(gate,'queued'))
    return True


def _gate_path(folder,name):
    base=Path(folder).resolve()
    if base.parent!=Path(tempfile.gettempdir()).resolve() or not base.name.startswith('etcrc-prefill-'):
        raise ValueError('Unexpected acceptance rendezvous directory')
    return base/name


def _await_file(path):
    deadline=time.monotonic()+30
    while not path.exists():
        if time.monotonic()>deadline:raise RuntimeError('Timed out waiting for acceptance batch')
        time.sleep(.01)


def verify(records,prompts,batched):
    import numpy as np
    groups=[[0],[1]]+([[0,1]] if batched else [])
    solo=[];evidence=[]
    for index,group in enumerate(groups):
        tags=[f'{index}-{i}' for i in group]
        for i,tag in zip(group,tags):
            row=records[tag]
            if (set(row['batch'])!=set(tags) or len(row['batch'])!=len(tags) or row['prompt']!=prompts[i]
                    or row['returned_prompt']!=prompts[i] or row['tokens']!=[row['raw']] or row['raw']!=row['projected']):
                raise ValueError(f'Prefill prompt, row or greedy top1 mismatch at {tag}: ' + str({k:v for k,v in row.items() if k!='hidden'}))
            h=np.asarray(row['hidden'],dtype=np.float32)
            if h.ndim!=1 or not h.size or not np.isfinite(h).all():raise ValueError('Invalid prefill hidden')
            if index<2:solo.append(h)
            else:
                d=[float(np.linalg.norm(h-ref)) for ref in solo]
                norm=float(np.linalg.norm(solo[i]))
                relative=d[i]/max(norm,1e-12)
                # bf16 batching may change individual coordinates. Check the full vector
                # and require unambiguous identification against the other solo row.
                if relative>.05 or d[i]>=.5*d[1-i]:
                    raise ValueError(f'Batched hidden differs from its solo prompt: relative={relative}, distances={d}')
                row=dict(row,relative_hidden_l2=relative,other_prompt_l2=d[1-i])
            evidence.append(dict(tag=tag,**{k:v for k,v in row.items() if k!='hidden'},hidden_sha256=digest(row['hidden'])))
    if np.array_equal(*solo):raise ValueError('Acceptance prompts produced indistinguishable hidden states')
    return evidence


def accept(engine,tokenizer,runtime,model,kind,concurrency,default_dir):
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind
    prompts=[list(tokenizer.encode(s,add_special_tokens=False)) for s in ('2 + 3 =','The opposite of cold is')]
    if prompts[0]==prompts[1] or not all(prompts):raise ValueError('Invalid acceptance prompts')
    uid=uuid.uuid4().hex;records={}
    def submit(index,group,pending,gate=None):
        for i in group:
            tag=f'{index}-{i}';rid='prefill-'+uid+'-'+tag
            extra={'paper_prefill':tag}
            if gate:extra['prefill_gate']=gate
            sp=SamplingParams(temperature=0.,max_tokens=1,detokenize=False,output_kind=RequestOutputKind.FINAL_ONLY,
                              extra_args=extra)
            engine.llm_engine.add_request(rid,dict(prompt_token_ids=prompts[i]),sp)
            pending[rid]=tag

    def drain(pending):
        while pending:
            for a in engine.llm_engine.step():
                if not a.finished:continue
                tag=pending.pop(a.request_id)
                row,=engine.collective_rpc('take_paper_prefill',args=(tag,))
                records[tag]=dict(row,returned_prompt=list(a.prompt_token_ids),tokens=list(a.outputs[0].token_ids))

    pending={}
    submit(0,[0],pending)
    drain(pending)
    from vllm.v1.engine.core_client import SyncMPClient
    if concurrency>=2 and isinstance(engine.llm_engine.engine_core,SyncMPClient):
        with tempfile.TemporaryDirectory(prefix='etcrc-prefill-') as tmp:
            submit(1,[1],pending,tmp)
            _await_file(_gate_path(tmp,'ready'))
            try:submit(2,[0,1],pending)
            finally:_gate_path(tmp,'queued').touch()
            drain(pending)
    else:
        submit(1,[1],pending)
        drain(pending)
        if concurrency>=2:
            submit(2,[0,1],pending)
            drain(pending)
    evidence=verify(records,prompts,concurrency>=2)
    if engine.collective_rpc('finish_paper_prefill')!=[True]:
        raise RuntimeError('Acceptance probes did not drain')
    if engine.llm_engine.reset_prefix_cache() is False:raise RuntimeError('Could not clear acceptance cache')
    receipt=dict(schema='paper-engine-prefill-v1',engine=kind,model_key=model,revision=runtime['revision'],
                 host_digest=runtime.get('_host_digest'),concurrency=concurrency,batch_checked=concurrency>=2,checks=evidence,engine_instance=uid)
    once(Path(runtime.get('_prefill_dir',default_dir))/f'{uid}.json',receipt)
    return receipt

"""Paper v0.2 budget-matched archive, exact finite-depth views and fitting."""
import hashlib
import fcntl
from collections import deque
import importlib.metadata
import socket
import json
import os
from pathlib import Path
import time
from contextlib import ExitStack
from functools import partial
from types import SimpleNamespace

import numpy as np
import torch

from .paper_collection_proof import CollectionProof, producers, producer_digest
from runner.cli import locked
from runner.carriers import CarrierDecoder, Missing
from runner.policy import CHEAP_KEYS, FAMILIES, cheap_from_observation
from . import etcrc
from treecore.greedy_stage1 import family as token_family, COMPACT_LOGITS, compact_action
from treecore.main_tree import QuestionTree, immutable_json
from treecore.tree_pilot import PAPER_DEN
from treecore.tree_pilot_analysis import ViewTree
from .paper_grade import Grader, GRADER_VERSION, visible_text
from .paper_review import PendingGrades, adjudicate
from treecore.value_dataset import atomic_json, encoded, file_sha

from .paper_transition import decode, handoff, stops, termination, thinking_limit

PROFILE = 'collect_ratio06_b16384'
ALIASES = {'cheap':'Cheap','pca32_hidden':'PCA32','pca32_hidden_plus_cheap':'PCA32+Cheap',
           'full_hidden':'FullHidden'}
BUDGET = 16384
ROOT_SEED = 2026111306
TRAIN_SEED = 2026110401


def sha(obj):
    return hashlib.sha256(encoded(obj).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


class NaturalEngine:
    """Resident vLLM V1 collector. Request IDs identify physical executions only."""
    def __init__(self, runtime, profile, archive_dir, *, batch_size=8, seed=2026103005):
        from transformers import AutoTokenizer
        from vllm import LLM
        self.cfg = dict(formal_main_budget=BUDGET, think_ratio=.6, context=32768, source=profile)
        if profile.get('think_ratio', .6) != .6 or not profile.get('force_think_close', True):
            raise ValueError('Collection requires the common thinking budget')
        self.root = Path(archive_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.profile = profile
        self.eos = set(profile['eos_ids'])
        self.tokenizer = AutoTokenizer.from_pretrained(runtime['model_path'],local_files_only=True)
        self.engine = LLM(model=str(runtime['model_path']),dtype='bfloat16',tensor_parallel_size=1,
                          max_model_len=32768,seed=seed,max_num_seqs=batch_size,
                          max_num_batched_tokens=2048,enable_prefix_caching=True,enable_chunked_prefill=True,
                          enforce_eager=True,generation_config='vllm',
                          gpu_memory_utilization=runtime.get('gpu_memory_utilization',.9),
                          kv_cache_memory_bytes=runtime.get('kv_cache_memory_bytes'),
                          worker_extension_cls='runner.carrier_hook.CarrierControls')
        self.engine.collective_rpc('install_carriers',args=(str(self.root),dict(
            formal_main_budget=BUDGET,think_ratio=.6,source=dict(profile,paper_capture=True))))
        from .paper_prefill import accept
        try:
            self.prefill=accept(self.engine,self.tokenizer,runtime,runtime.get('_model_key',runtime.get('model_profile',str(runtime['model_path']))),
                                'natural',batch_size,self.root/'prefill')
        except BaseException:
            self.close()
            raise
        self.active={}
        self.ready=[]

    def close(self):
        engine=getattr(self,'engine',None)
        if engine is not None:
            try:
                core=engine.llm_engine.engine_core
                if hasattr(core,'shutdown'): core.shutdown()
            finally:
                self.engine=None

    def add(self, r):
        prompt = list(r['prompt_token_ids'])
        prefix = list(r.get('prefix_ids', ()))
        folder = Path(r['folder']).resolve()
        folder.relative_to(self.root)
        key = r['id']
        if key in self.active:
            raise ValueError('Duplicate active request')
        # A shorter local budget is used only by the explicit GPU smoke command.
        cap = min(BUDGET, len(prefix) + r.get('max_new_tokens', BUDGET))
        cfg = dict(self.cfg, formal_main_budget=cap)
        limit = thinking_limit(cfg)
        ends = stops(cfg, 'thinking')
        if (not prompt or len(prompt)+cap>cfg['context'] or not 0<limit<cap or
                len(prefix)>limit or any(t in ends for t in prefix[:-1])):
            raise ValueError('Invalid collection continuation')
        state = SimpleNamespace(key=key, r=r, folder=folder, prompt=prompt, cfg=cfg,
                                prefix=prefix, ids=[], trace=[], events=[], cached=0, prefill=0, calls=0)
        if len(prefix) == limit or (prefix and prefix[-1] in ends):
            # The S alternative itself can be the last thought token, even EOS.
            self._answer(state)
        else:
            self._submit(state, 'thinking', prompt+prefix, limit-len(prefix))

    def _answer(self, state):
        ids, _, state.transition = handoff(self.tokenizer, state.cfg, state.prompt, state.prefix+state.ids)
        self._submit(state, 'answer', ids, state.transition['answer_limit'])

    def _submit(self, state, phase, full, limit):
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind
        answer = phase == 'answer'
        rid = state.key + ':' + phase
        spec = dict(call_key=rid, offset=len(state.prefix)+len(state.ids),
                    history=[] if answer else state.r.get('history', []),
                    prompt_length=len(state.prompt), closed=answer, folder=str(state.folder),
                    capture=not answer and state.r.get('capture', True))
        params = SamplingParams(temperature=0, top_p=1, max_tokens=limit,
                                stop_token_ids=stops(state.cfg, phase), detokenize=False,
                                output_kind=RequestOutputKind.FINAL_ONLY, extra_args={'carrier':spec})
        self.engine.llm_engine.add_request(rid, dict(prompt_token_ids=full), params)
        state.full, state.phase, state.limit = full, phase, limit
        state.calls += 1
        state.prefill += len(full)
        self.active[state.key] = state

    def step(self):
        out = []
        if not self.active:
            return out
        for ans in self.engine.llm_engine.step():
            if not ans.finished:
                continue
            rid = ans.request_id
            key, phase = rid.rsplit(':', 1)
            state = self.active.pop(key)
            trace, events = self.engine.collective_rpc('pop_carrier', args=(rid,))[0]
            ids = list(ans.outputs[0].token_ids)
            if (phase != state.phase or not 0<len(ids)<=state.limit or state.full!=list(ans.prompt_token_ids)
                    or ids!=[t[2] for t in trace] or any(t[4] for t in trace)
                    or (phase=='answer' and (events or any(t[5] for t in trace)))):
                raise ValueError('Two-phase generation trace mismatch')
            state.ids.extend(ids)
            state.trace.extend(trace)
            state.events.extend(events)
            cached = getattr(ans,'num_cached_tokens',None)
            state.cached = state.cached + cached if isinstance(cached,int) and state.cached is not None else None
            if phase == 'thinking':
                self._answer(state)
                continue
            termination(state.cfg, ids, state.limit)
            out.append(dict(id=key, token_ids=state.ids, events=state.events, trace=state.trace,
                            num_cached_tokens=state.cached, prefill_tokens=state.prefill,
                            prefill_requests=state.calls, gpu_sampled_tokens=len(state.trace),
                            cache_sequence_length=len(state.full)+len(ids)-1,
                            transition=dict(state.transition, answer_tokens=len(ids))))
        return out

    def run_batch(self, requests):
        requests=list(requests)
        if len({r['id'] for r in requests})!=len(requests) or self.active or self.ready:
            raise ValueError('run_batch requires distinct IDs and an idle engine')
        for r in requests:
            self.add(r)
        results={}
        while self.active or self.ready:
            results.update((r['id'],r) for r in self.step())
        return [results[r['id']] for r in requests]


def grade_leaf(scorer, tokenizer, root, release, qid, text, reference, termination):
    """The same isolated DEER worker and visible text as validation and online testing."""
    q = dict(question_id=qid, dataset='math', reference=reference)
    ans = dict(visible=visible_text(tokenizer, text), termination=termination)
    result = adjudicate(root, release, q, ans, scorer(q, ans))
    if result.get('question_id') != qid:
        raise ValueError('DEER returned a grade for another training question')
    return result


class PaperCarrierDecoder(CarrierDecoder):
    """Retain generated tokens and hidden states while a DEER grade is outstanding."""
    def render(self, ids, details):
        cfg = dict(formal_main_budget=self.budget, think_ratio=.6, context=32768, source=self.protocol)
        n = details['thinking_tokens']
        _, tail, expected = handoff(self.tok, cfg, [], ids[:n])
        answer = ids[n:]
        termination(cfg, answer, expected['answer_limit'])
        if details != dict(expected, answer_tokens=len(answer)):
            raise ValueError('Training handoff does not match charged tokens')
        return tail + decode(self.tok, answer)

    def render_carrier(self, result):
        details = {k:result[k] for k in ('transition_reason','thinking_tokens','thinking_content_tokens',
                                         'answer_limit','answer_tokens','forced_close')}
        return self.render(result['token_ids'], details)

    def finish(self, r):
        r.completion = self.render(r.ids, r.transition)
        if any(e['step'] >= r.transition['thinking_content_tokens'] for e in r.events
               if e['step'] not in r.forced):
            raise ValueError('Captured event outside the thinking interval')
        r.accounting.update(r.transition, unclosed_budget_truncation=False,
                            natural_close_step=(r.transition['thinking_tokens']-1
                                                if r.transition['transition_reason']=='natural' else None))
        return super().finish(r)

    def _publish(self, folder, result):
        grade = result['grade']
        if grade.get('correct') not in (0, 1):
            pending = dict(result=result, sidecars={n: file_sha(folder/n)
                                                   for n in ('completion.txt', 'tokens.jsonl')})
            atomic_json(folder/'pending_grade.json', pending)
            raise PendingGrades(f"Pending grade for {result['question_id']} in {folder}")
        if grade.get('grader_version') != GRADER_VERSION:
            raise ValueError('Incorrect training grader')
        outcome = super()._publish(folder, result)
        (folder/'pending_grade.json').unlink(missing_ok=True)
        return outcome

    def generate(self, question, folder, *, carrier_id, **kw):
        try:
            return super().generate(question, folder, carrier_id=carrier_id, **kw)
        except Missing:
            # A worker may have stopped after decoding but before the first valid grade.
            path = next(folder.parents[2].glob(f'attempt-*/carriers/{carrier_id}/pending_grade.json'), None)
            if path is None:
                raise
        saved = read(path)
        result = saved['result']
        if (result['carrier_id'] != carrier_id or result['question_id'] != question['question_id']
                or result['protocol_version'] != self.version or result['directory'] != str(path.parent.relative_to(self.project))
                or saved['sidecars'] != {n: file_sha(path.parent/n) for n in ('completion.txt', 'tokens.jsonl')}):
            raise ValueError('Changed pending training trajectory')
        text = self.render_carrier(result)
        if text != (path.parent/'completion.txt').read_text():
            raise ValueError('Pending training text does not match tokens')
        result['grade'] = self.grader(text, question['reference'], result['termination_reason'])
        self._publish(path.parent, result)
        self.finished.pop(carrier_id)
        # Reuse the full producer, parent, prefix and hidden-state checks on recovery.
        return super().generate(question, folder, carrier_id=carrier_id, **kw)


def extract_view(data, depth):
    """References to physical carriers retain the actual all-Allow tail at the cut."""
    if not 1<=depth<=data['depth']:
        raise ValueError('Depth outside physical archive')
    if data.get('utility_length_denominator')!=PAPER_DEN:
        raise ValueError('Wrong paper tree utility denominator')
    edges={(e['source_node_id'],e['action']):e for e in data['edges']}
    leaves=[p for p in data['paths'] if p['depth_limit']==depth]
    rootmap={r['root_id']:r for r in data['roots']}
    reached=set()
    path_rows=[]
    for p in leaves:
        root=rootmap[p['root_id']]
        node=root['node_id']
        ids=[]
        for a in p['actual_actions']:
            ids.append(node)
            reached.add(node)
            node=edges[node,a]['destination_node_id']
        if not ids or len(ids)>depth or (len(ids)<depth and node is not None):
            raise ValueError('Invalid terminal path')
        tail=data['carriers'][p['carrier_id']]
        if p['R']!=tail['grade']['correct'] or p['L_remaining']!=len(tail['token_ids'])-root['step']:
            raise ValueError('Incorrect all-Allow tail')
        path_rows.append({**p,'nodes':ids})
    for root in rootmap:
        actions=[p['actual_actions'] for p in path_rows if p['root_id']==root]
        if len(actions)!=len(set(actions)) or sum(2**(depth-len(s)) for s in actions)!=2**depth or any(
                s[:j] in actions for s in actions for j in range(1,len(s))):
            raise ValueError('Incomplete tree probability mass')
    physical={c['carrier_id'] for c in data['carriers'].values() if c['parent_carrier_id'] is None}
    physical.update(edges[nid,a]['carrier_id'] for nid in reached for a in 'AS')
    return dict(depth=depth,utility_length_denominator=PAPER_DEN,roots=data['roots'],nodes=sorted(reached),paths=path_rows,
                logical_remaining_tokens=sum(p['L_remaining'] for p in path_rows),
                truncated_leaves=sum(p['termination_reason']=='MAX_NEW_TOKENS' for p in path_rows),
                estimated_standalone_new_tokens=sum(data['carriers'][cid]['new_tokens'] for cid in physical))


def verify_physical(root, data, proof):
    """Fail closed on a missing carrier or a changed sidecar during archive resumption."""
    proof.archive(data)
    tree=ViewTree(data)
    if tree.denominator!=PAPER_DEN:
        raise ValueError('Wrong paper tree utility denominator')
    tree.verify_targets()
    checked={}
    def verified(rel,digest):
        old=checked.get(rel)
        if old is not None:
            if old!=digest: raise ValueError('Conflicting blob references')
            return
        path=(root/rel).resolve()
        path.relative_to(root)
        if file_sha(path)!=digest: raise ValueError('Physical archive checksum mismatch: '+str(rel))
        checked[rel]=digest
    for c in data['carriers'].values():
        directory=Path(c['directory'])
        proof=read(root/directory/'receipt.json')
        verified(directory/'outcome.json',proof['sha256'])
        if read(root/directory/'outcome.json')!=c: raise ValueError('Carrier differs from its physical archive')
        for filename in ('tokens.jsonl','completion.txt'):
            verified(directory/filename,proof['sidecars'][filename])
        for event in c['events']:
            obs=event['observation']
            compact=obs.get('logit_storage')==COMPACT_LOGITS
            if compact: compact_action(obs,set(data['trigger_ids']))
            for key in (('hidden',) if compact else ('hidden','raw_logits')):
                blob=event['observation'][key]
                verified(Path(blob['file']),blob['sha256'])


def _coverage(data, view, elapsed):
    carriers=list(data['carriers'].values())
    trunk=next(c for c in carriers if c['parent_carrier_id'] is None)
    return dict(physical_carriers=len(carriers),physical_new_tokens=sum(c['new_tokens'] for c in carriers),
                gpu_sampled_tokens=sum(c['gpu_sampled_tokens'] for c in carriers),
                prefill_tokens=sum(c['prefill_tokens'] for c in carriers),
                reported_cached_tokens=sum(c['cached_prefix_tokens'] or 0 for c in carriers),
                cache_count_available=all(c['cached_prefix_tokens'] is not None for c in carriers),
                wall_seconds_current_attempt=elapsed,roots=len(view['roots']),leaves=len(view['paths']),
                logical_remaining_tokens=sum(p['L_remaining'] for p in view['paths']),
                carriers_forced_closed=sum(c['forced_close'] for c in carriers),
                carriers_thinking_eos=sum(c['transition_reason']=='thinking_eos' for c in carriers),
                carriers_naturally_closed=sum(c['natural_close_step'] is not None for c in carriers),
                carriers_truncated_unclosed=sum(c['unclosed_budget_truncation'] for c in carriers),
                leaves_truncated=sum(p['termination_reason']=='MAX_NEW_TOKENS' for p in view['paths']),
                natural_close_step=trunk['natural_close_step'],unclosed_budget_truncation=trunk['unclosed_budget_truncation'],
                vanilla_events_after_9830=sum(e['step']>=9830 for e in trunk['events']),
                roots_after_9830=sum(r['step']>=9830 for r in view['roots']))


def collect(runtime, collection_dir, rows, *, model_key, depth, profile, encode_prompt,
            campaign_id, release_digest, campaign_root, batch_size=8, indices=None):
    """Pass the complete ordered training panel even when executing only a shard."""
    out=Path(collection_dir).resolve()
    out.mkdir(parents=True,exist_ok=True)
    rows=list(rows)
    if not rows or not 1<=depth<=4 or batch_size<1 or any(q['partition']!='train' for q in rows):
        raise ValueError('Invalid training collection')
    ids=[q['question_id'] for q in rows]
    if len(set(ids))!=len(ids) or len({q['group_id'] for q in rows})!=len(ids):
        raise ValueError('Duplicate training question/group')
    manifest=dict(schema='etcrc-paper-v0.2-tree',campaign_id=campaign_id,release_digest=release_digest,profile_id=PROFILE,think_ratio=.6,
                  force_think_close=True,depth=depth,model_key=model_key,revision=runtime['revision'],
                  profile=profile,budget=BUDGET,ids=ids,panel_sha256=sha(rows),root_seed=ROOT_SEED,
                  utility_length_denominator=PAPER_DEN,
                  generation='vllm_v1_bf16_greedy_tp1',logit_storage=COMPACT_LOGITS,grader=GRADER_VERSION)
    version=sha(manifest)
    proof=CollectionProof(campaign_root,manifest,campaign_id,release_digest)
    with locked(out/'manifest.lock'):
        immutable_json(out/'manifest.json',manifest)
    order=list(range(len(rows))) if indices is None else list(indices)
    if len(set(order))!=len(order) or any(not 0<=i<len(rows) for i in order):
        raise ValueError('Bad collection indices')
    def sealed(i):
        receipt=out/f'{i:04}'/'result.json'
        if not receipt.exists(): return False
        r=read(receipt)
        if r['version']!=version or r['question_id']!=ids[i] or file_sha(receipt.parent/r['attempt']/'view.json')!=r['archive_sha256']:
            raise ValueError('Different or corrupt sealed tree')
        data=read(receipt.parent/r['attempt']/'view.json')
        if producers(data)!=r.get('producers'): raise ValueError('Sealed collection producer mismatch')
        verify_physical(out,data,proof)
        for k,digest in r['views'].items():
            if file_sha(out/'views'/k/f'{i:04}.json')!=digest:
                raise ValueError('Changed shallow view')
        return True
    todo=deque(i for i in order if not sealed(i))
    if not todo: return
    started=time.monotonic()
    engine=NaturalEngine(runtime,profile,out,batch_size=batch_size)
    with ExitStack() as stack:
        if hasattr(engine,'close'): stack.callback(engine.close)
        meter=dict(version=version,engine_start_seconds=time.monotonic()-started,gpu_count=1,host=socket.gethostname(),pid=os.getpid(),seed=2026103005,
                   batch_size=batch_size,requested_indices=order,completed_indices=[],engine_steps=0,
                   max_active_requests=0,gpu_sampled_tokens=0,prefill_tokens=0,reported_cached_tokens=0,
                   new_carriers=0,grade_seconds=0.,engine_step_seconds=0.,archive_seconds=0.)
        for pkg in ('torch','numpy','vllm','transformers'):
            try: meter[pkg]=importlib.metadata.version(pkg)
            except importlib.metadata.PackageNotFoundError: pass
        log=out/'workers'/f'{socket.gethostname()}-{os.getpid()}-{time.time_ns()}.json'
        def snapshot():
            meter['wall_seconds']=time.monotonic()-started
            meter['one_gpu_hours']=meter['wall_seconds']/3600
            if hasattr(engine,'engine'):
                try: meter['device']=engine.engine.collective_rpc('carrier_device_info')[0]
                except Exception as e: meter['device_query_error']=str(e)
            atomic_json(log,meter)
        def finish_meter(exc_type,exc,tb):
            meter['status']='interrupted' if exc_type else 'complete'
            if exc_type:
                meter['error']={'type':exc_type.__name__,'message':str(exc)}
            snapshot()
            return False
        stack.push(finish_meter)
        meter['status']='running'
        scorer=stack.enter_context(Grader())
        scorer.start()
        def grader(qid,*args):
            start=time.monotonic()
            try: return grade_leaf(scorer,engine.tokenizer,campaign_root,release_digest,qid,*args)
            finally: meter['grade_seconds']+=time.monotonic()-start
        dec=PaperCarrierDecoder(out,None,engine.tokenizer,dict(profile,collection_identity=version,paper_capture=True),
                           None,device='cpu',budget=BUDGET,grader=grader)
        uid=engine.prefill['engine_instance']
        host=runtime['_host_digest']
        record=Path(campaign_root)/'release/hosts'/host/'prefill'/(uid+'.json')
        if read(record)!=engine.prefill: raise ValueError('Persisted natural prefill differs from live engine')
        dec.producer=dict(host_digest=host,engine_instance=uid,prefill_sha256=file_sha(record),concurrency=batch_size)
        proof.engine(dec.producer)
        dec.verify_producer=proof.carrier
        meter['producer']=dec.producer
        snapshot()
        dec.finished={}
        pending={}
        deferred=[]
        def defer(job, exc):
            deferred.append(str(exc))
            meter['pending_grade_indices'] = sorted(set(meter.get('pending_grade_indices', [])) | {job.i})
            for cid in [k for k,v in dec.finished.items() if v['question_id']==job.q['question_id']]:
                dec.finished.pop(cid)
            job.guard.close()
            snapshot()

        def next_job():
            for _ in range(len(todo)):
                i=todo.popleft()
                dest=out/f'{i:04}'
                dest.mkdir(exist_ok=True)
                guard=ExitStack()
                fd=guard.enter_context((dest/'task.lock').open('a'))
                try:
                    fcntl.flock(fd,fcntl.LOCK_EX | (fcntl.LOCK_NB if pending else 0))
                except BlockingIOError:
                    guard.close()
                    todo.append(i)
                    continue
                if sealed(i):
                    guard.close()
                    continue
                stack.callback(guard.close)
                q=rows[i]
                sealed_attempts=sorted(dest.glob('attempt-*/COMPLETE.json'))
                attempt=sealed_attempts[-1].parent if sealed_attempts else dest/f'attempt-{time.time_ns()}'
                if sealed_attempts:
                    if read(attempt/'COMPLETE.json')['view_sha256']!=file_sha(attempt/'view.json'):
                        raise ValueError('Interrupted archive checksum mismatch')
                    verify_physical(out,read(attempt/'view.json'),proof)
                return SimpleNamespace(i=i,q=dict(q,prompt_token_ids=list(encode_prompt(engine.tokenizer,q))),
                                       guard=guard,dest=dest,start=time.monotonic(),
                                       attempt=attempt)
        def fill(job=None):
            while True:
                if job is None: job=next_job()
                if job is None: return
                dec.grader=partial(grader,job.q['question_id'])
                tree=QuestionTree(out,job.q,job.attempt,dec,depth=depth,root_seed=ROOT_SEED,denominator=PAPER_DEN)
                try:
                    if not (job.attempt/'COMPLETE.json').exists():
                        tree.collect()
                except PendingGrades as exc:
                    defer(job,exc)
                    job=None
                    continue
                except Missing as missing:
                    row=dec.start(missing.args[0])
                    hist=[dict(step=e['step'],candidate_token_id=e['candidate_token_id']) for e in row.events]
                    engine.add(dict(id=row.cid,prompt_token_ids=row.prompt,prefix_ids=row.ids,
                                    folder=str(row.folder),history=hist))
                    pending[row.cid]=(job,row)
                    return
                data=read(job.attempt/'view.json')
                checksum=file_sha(job.attempt/'view.json')
                provenance=dict(version=version,question_id=job.q['question_id'],attempt=job.attempt.name,archive_sha256=checksum,producers=producers(data))
                views={}
                for k in range(1,depth+1):
                    v=extract_view(data,k)
                    vp=out/'views'/f'k{k}'/f'{job.i:04}.json'
                    immutable_json(vp,dict(**v,producer_sha256=producer_digest(provenance),version=version,question_id=job.q['question_id'],
                                            archive_sha256=checksum,archive=str((job.attempt/'view.json').relative_to(out))))
                    views[f'k{k}']=file_sha(vp)
                receipt=dict(**provenance,worker_log=str(log.relative_to(out)),
                             views=views,cost=_coverage(data,v,time.monotonic()-job.start))
                atomic_json(job.dest/'result.json',receipt)
                meter['completed_indices'].append(job.i)
                snapshot()
                for cid in tree.carriers:
                    dec.finished.pop(cid,None)
                job.guard.close()
                job=None
        for _ in range(batch_size): fill()
        while pending or todo:
            if not pending:
                for _ in range(batch_size): fill()
                if not pending: continue
            start=time.monotonic()
            meter['max_active_requests']=max(meter['max_active_requests'],len(pending))
            answers=engine.step()
            meter['engine_steps']+=1
            meter['engine_step_seconds']+=time.monotonic()-start
            for ans in answers:
                job,row=pending.pop(ans['id'])
                row.cached_tokens=ans['num_cached_tokens']
                meter['new_carriers']+=1
                meter['gpu_sampled_tokens']+=len(ans['trace'])
                row.transition=ans['transition']
                row.accounting={k:ans[k] for k in ('prefill_tokens','prefill_requests','cache_sequence_length')}
                meter['prefill_tokens']+=ans['prefill_tokens']
                meter['reported_cached_tokens']+=row.cached_tokens or 0
                for top,val,token,score,close,legal in ans['trace']:
                    dec.commit(row,dict(candidate_token_id=top,committed_token_id=token,candidate_is_trigger=top in dec.sr,
                                        candidate_raw_logit=val,committed_raw_logit=score,requested_action='Allow',
                                        effective_action='Allow',fallback_reason=None),legal)
                row.events.extend(dict(**event,trigger_family=token_family(engine.tokenizer,event['candidate_token_id']))
                                  for event in ans['events'])
                if not dec.done(row):
                    raise ValueError('Premature answer termination')
                start=time.monotonic()
                dec.grader=partial(grader,job.q['question_id'])
                try: dec.finish(row)
                except PendingGrades as exc:
                    defer(job,exc)
                    job=None
                meter['archive_seconds']+=time.monotonic()-start
                fill(job)
        if deferred:
            raise PendingGrades(f"{len(deferred)} training questions pending. Run paper.py review and resume. {deferred[0]}")


def _scale(a):
    a=np.asarray(a,dtype=np.float64)
    return np.where(a<1e-9,1.,a)


def preprocess(hidden, cheap, family, shared=None):
    """All input rows must be unique decision nodes reachable in this view."""
    family=ALIASES.get(family,family)
    prep={}
    parts=[]
    if family not in ALIASES.values(): raise ValueError('Unknown input family')
    if family!='Cheap':
        h=np.array(hidden,dtype=np.float64,copy=True)
        if h.ndim!=2 or not np.isfinite(h).all():
            raise ValueError('Invalid hidden observations')
        prep['mean']=h.mean(0) if shared is None else shared['mean']
        h-=prep['mean']
        if family.startswith('PCA32'):
            if min(h.shape)<32: raise ValueError('PCA-32 requires at least 32 observations and hidden dimensions')
            if shared is None:
                from scipy.linalg import eigh
                _, vectors=eigh(h.T @ h, subset_by_index=[h.shape[1]-32,h.shape[1]-1],check_finite=False)
                basis=vectors[:,::-1].T.copy()
                pivot=basis[np.arange(32),np.argmax(abs(basis),axis=1)]
                basis*=np.where(pivot<0,-1.,1.)[:,None]
            else:
                basis=shared['basis']
            prep['basis']=basis
            projected=h @ basis.T
            prep['pca_scale']=_scale(projected.std(0)) if shared is None else shared['pca_scale']
            parts.append(projected/prep['pca_scale'])
        else:
            prep['scale']=_scale(h.std(0))
            parts.append(h/prep['scale'])
    if 'Cheap' in family:
        c=np.asarray(cheap,dtype=np.float64)
        if c.ndim!=2 or c.shape[1]!=19 or not np.isfinite(c).all():
            raise ValueError('Invalid Cheap observations')
        prep['cheap_mean']=c.mean(0)
        prep['cheap_scale']=_scale(c.std(0))
        parts.append((c-prep['cheap_mean'])/prep['cheap_scale'])
    return np.concatenate(parts,axis=1).astype(np.float32),prep


def fit(collection_dir, fit_dir, *, depth, family, model_key, revision, expected_questions=500, expected_ids=None, expected_panel=None, release_digest, campaign_id, campaign_root):
    """Fit the dynamic ETCRC heads for all validation candidates."""
    from .paper_store import contract
    etcrc.check_training(contract()['training'], TRAIN_SEED)
    start=time.monotonic()
    root=Path(collection_dir).resolve()
    out=Path(fit_dir)
    out.mkdir(parents=True,exist_ok=True)
    family=ALIASES.get(family,family)
    if family not in ALIASES.values(): raise ValueError('Unknown feature family')
    manifest=read(root/'manifest.json')
    if manifest.get('utility_length_denominator')!=PAPER_DEN:
        raise ValueError('Wrong paper tree utility denominator')
    provenance=CollectionProof(campaign_root,manifest,campaign_id,release_digest)
    if (manifest.get('schema'),manifest.get('profile_id'),manifest.get('think_ratio'),manifest.get('force_think_close'),
        manifest.get('model_key'),manifest.get('revision'),manifest.get('budget')) != (
            'etcrc-paper-v0.2-tree',PROFILE,.6,True,model_key,revision,BUDGET):
        raise ValueError('Expected budget-matched collection for the selected model')
    if expected_panel is not None and manifest['panel_sha256']!=sha(expected_panel):
        raise ValueError('Training panel content differs from frozen data')
    ids=manifest['ids']
    if len(ids)!=len(set(ids)) or len(ids)!=expected_questions or (expected_ids is not None and list(expected_ids)!=ids):
        raise ValueError('Training panel membership changed')
    version=sha(manifest)
    hidden=[]; cheap=[]; paths=[]; actions=[]; masks=[]; gains=[]
    view_checks=[]; producer_checks=[]; eligible=[]; groups=set(); sample_ids=[]; root_count=0; panel_rows=[]
    node_questions=[]; leaf_questions=[]
    for i,qid in enumerate(ids):
        proof=read(root/f'{i:04}'/'result.json')
        vp=root/'views'/f'k{depth}'/f'{i:04}.json'
        vsha=file_sha(vp)
        if proof['version']!=version or proof['question_id']!=qid or proof['views'][f'k{depth}']!=vsha:
            raise ValueError('View receipt mismatch')
        v=read(vp)
        ap=root/v['archive']
        if ap.resolve()!=(root/f'{i:04}'/proof['attempt']/'view.json').resolve() or vsha in view_checks:
            raise ValueError('Unexpected physical archive reference')
        view_checks.append(vsha)
        if (v['archive_sha256']!=proof['archive_sha256'] or
                v['version']!=version or v['question_id']!=qid):
            raise ValueError('Archive checksum mismatch')
        if v.get('producer_sha256')!=producer_digest(proof): raise ValueError('Changed collection view provenance')
        producer_checks.append(v['producer_sha256'])
        data=provenance.question(root,i,qid,proof)
        ViewTree(data).verify_targets()
        q,=data['questions']
        panel_rows.append({k:x for k,x in q.items() if k!='prompt_token_ids'})
        if q['partition']!='train' or q['question_id']!=qid or q['group_id'] in groups or data['version']!=version:
            raise ValueError('Archive group, partition or model mismatch')
        groups.add(q['group_id'])
        exact=extract_view(data,depth)
        if any(exact[k]!=v[k] for k in exact):
            raise ValueError('View does not match physical tree')
        if not v['roots']: continue
        eligible.append(qid)
        root_count+=len(v['roots'])
        features={f['node_id']:f for f in data['features']}
        index={}
        for nid in v['nodes']:
            f=features[nid]
            if f['group_id']!=q['group_id'] or f['partition']!='train': raise ValueError('Feature leakage')
            index[nid]=len(sample_ids)
            sample_ids.append(nid)
            if family!='Cheap':
                blob=f['hidden']
                path=root/blob['file']
                if file_sha(path)!=blob['sha256']: raise ValueError('Hidden checksum mismatch')
                h=np.fromfile(path,dtype='<f4')
                if len(h)!=manifest['profile']['hidden_size']: raise ValueError('Hidden width mismatch')
                hidden.append(h)
            # All arms use the same causal threshold inputs. Only Cheap arms
            # concatenate the full observation to the MLP's input.
            cheap.append(cheap_from_observation(f,data['states'][nid]['trigger_family']))
            node_questions.append(i)
        for r in v['roots']:
            for leaf in v['paths']:
                if leaf['root_id']!=r['root_id']: continue
                seq=leaf['actual_actions']; n=len(seq); pad=depth-n
                paths.append([index[node] for node in leaf['nodes']]+[0]*pad)
                actions.append([a=='S' for a in seq]+[False]*pad)
                masks.append([True]*n+[False]*pad)
                gains.append((leaf['R']-leaf['L_remaining']*etcrc.LAMBDA_TRAIN)/len(v['roots']))
                leaf_questions.append(i)
    if sha(panel_rows)!=manifest['panel_sha256']: raise ValueError('Archived training panel content changed')
    if not eligible: raise ValueError('Training panel has no eligible roots')
    identity=sha([version,view_checks,producer_checks,depth,family,TRAIN_SEED,etcrc.recipe()])
    with locked(out/'fit.lock'):
        if (out/'models.json').exists():
            saved=read(out/'models.json')
            if saved.get('recipe')!=etcrc.recipe() or saved.get('release_digest')!=release_digest or saved['inputs']!=identity or any(file_sha(out/m['file'])!=m['sha256'] for m in saved['models']) or (
                    file_sha(out/'prep.npz')!=saved['prep_sha256'] or file_sha(out/'training.json')!=saved['training_sha256']):
                raise ValueError('Different inputs or corrupt fit')
            if family.startswith('PCA32'):
                transform=root/'transforms'/f'k{depth}'/'pca32.npz'
                checksum=file_sha(transform)
                if saved['shared_pca_sha256']!=checksum or read(transform.parent/'identity.json')!=dict(
                        source=sha([version,view_checks,depth]),sha256=checksum):
                    raise ValueError('Shared PCA32 transform mismatch')
            return saved
        import contextlib
        try:
            from threadpoolctl import threadpool_limits
            limit=threadpool_limits(limits=2)
        except ImportError:
            limit=contextlib.nullcontext()
        with limit:
            shared_sha=None
            if family.startswith('PCA32'):
                tdir=root/'transforms'/f'k{depth}'
                tdir.mkdir(parents=True,exist_ok=True)
                artifact=tdir/'pca32.npz'
                meta=tdir/'identity.json'
                source=sha([version,view_checks,depth])
                with locked(tdir/'write.lock'):
                    if not meta.exists():
                        _,basis_prep=preprocess(hidden,None,'PCA32')
                        np.savez(artifact,**basis_prep)
                        atomic_json(meta,dict(source=source,sha256=file_sha(artifact)))
                    if read(meta)!=dict(source=source,sha256=file_sha(artifact)):
                        raise ValueError('Shared PCA32 transform mismatch')
                    with np.load(artifact,allow_pickle=False) as transform:
                        x,prep=preprocess(hidden,cheap,family,transform)
                    shared_sha=file_sha(artifact)
            else:
                x,prep=preprocess(hidden,cheap,family)
        reference=x[0].tolist()
        np.savez(out/'prep.npz',**prep)
        prep_sha=file_sha(out/'prep.npz')
        x=torch.from_numpy(x)
        plan=[torch.tensor(a) for a in (paths,actions,masks)]
        observations=torch.from_numpy(np.stack(cheap))
        context=etcrc.features(observations[:,CHEAP_KEYS.index('generated_tokens_before_candidate')],
                               observations[:,CHEAP_KEYS.index('suppression_logit_gap')],
                               observations[:,CHEAP_KEYS.index('previous_triggers_in_128_tokens')],
                               observations[:,len(CHEAP_KEYS):])
        heads,losses=etcrc.fit_heads(x,context,plan,torch.tensor(gains,dtype=torch.float64),
                                    node_questions,leaf_questions,len(ids),etcrc.EPOCHS,TRAIN_SEED)
        models=[]
        for epoch in etcrc.EPOCHS:
            name=f'e{epoch}'
            fp=out/(name+'.pt')
            tmp=fp.with_suffix('.tmp')
            torch.save(dict(**heads[epoch],epoch=epoch,release_digest=release_digest,
                            method=etcrc.METHOD,dimension=x.shape[1],model_key=model_key,
                            model_revision=revision,depth=depth,family=family,
                            prep_sha256=prep_sha,prep_file='prep.npz',inputs=identity),tmp)
            tmp.replace(fp)
            models.append(dict(epoch=epoch,seed=TRAIN_SEED,name=name,file=fp.name,sha256=file_sha(fp)))
        atomic_json(out/'training.json',dict(view_sha256=view_checks,producer_sha256=producer_checks,eligible_questions=eligible,depth=depth,
                    roots=root_count,leaves=len(gains),reached_nodes=sample_ids,preupdate_loss=losses,
                    elapsed_seconds=time.monotonic()-start,reference_vector=reference,reference_node=sample_ids[0],cheap_fields=list(CHEAP_KEYS)+list(FAMILIES),
                    empty_support='original candidate probability, gap zero, rank one',seed=TRAIN_SEED))
        result=dict(release_digest=release_digest,recipe=etcrc.recipe(),shared_pca_sha256=shared_sha,inputs=identity,version=version,family=family,depth=depth,model_key=model_key,revision=revision,
                    models=models,prep_file='prep.npz',prep_sha256=prep_sha,training_sha256=file_sha(out/'training.json'),
                    eligible_questions=len(eligible),roots=root_count,leaves=len(paths))
        atomic_json(out/'models.json',result)
        return result

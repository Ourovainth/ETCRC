"""CGRS injected-HF generate contract, v1. No loader and no GPU admission.

Version etcrc_matched_greedy_b16384_v2. Old HF-v1 and all its evidence retained.
CPU tests supply a non-neural forward stub writing real DynamicCache tensors.
Real supplied models require a trusted caller's per-forward authorization gate.
This module cannot load models or turn an authorization JSON into executable code.
Full-text author requests use fresh caches; repeated inputs are fully charged.
"""
from functools import lru_cache
import ast
import contextlib
import copy
import io
import json
import math
import os
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import torch
from transformers import DynamicCache

from .cgrs_cpu import (COMMIT, IDS, INDUCER, CLOSURE, Harness, NullProgress,
                       OuterWrapper, Params, author_functions, repair_native_closure, sha)
from .v2.sampling import Stream
from .v3.boundary import common_prefix
from .v3.hf_backend import tensor_sha


class JobStop(RuntimeError):
    """A whole-job guard, never an internal paragraph boundary."""


class ContractError(ValueError):
    pass


def decode(tok, ids):
    return tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def rows_json(rows):
    # Zero-probability entries are legal. JSON has no IEEE infinity literal.
    return [[[i, '-inf' if v.logprob == -math.inf else v.logprob] for i,v in r.items()] for r in rows]


def checked_certainty(rows, original):
    # Keep the original float64 reduction. Reject the undefined input, no clamp.
    if rows and len(rows[0]) <= 1:
        raise ContractError('AUTHOR_ENTROPY_FIRST_ROW_WIDTH_LE_1')
    for row in rows:
        for entry in row.values():
            lp = float(entry.logprob)
            if math.isnan(lp) or lp > 0:
                raise ContractError('INVALID_RETURNED_LOGPROB')
    value = float(original(rows))
    if not math.isfinite(value):
        raise ContractError('NONFINITE_AUTHOR_CERTAINTY')
    return value


class Journal:
    """Append-only, sufficient to independently reconstruct scalar costs."""
    def __init__(self, path=None):
        self.path = None if path is None else Path(path)
        self.events = []
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self.path.exists():
                raise FileExistsError(self.path)

    def add(self, kind, **data):
        event = dict(index=len(self.events), kind=kind, **data)
        # Refuse non-JSON numerical values at the boundary.
        line = json.dumps(event, ensure_ascii=False, allow_nan=False)
        if self.path is not None:
            with self.path.open('a') as f:
                f.write(line + '\n')
                f.flush()
        self.events.append(event)
        return event


def totals(events):
    out = dict(main_model_generated=0, probe_model_generated=0,
               main_injected_standalone_tokens=0, main_context_touching_novel_tokens=0,
               reused_generated_marker_chars=0, forward_attempts=0, forward_successes=0,
               forward_failures=0, main_actual_input=0, probe_actual_input=0,
               prefill_input=0, incremental_input=0, replayed_context_input=0,
               gate_draws=0, probe_draws=0, controller_calls=0,controller_factory_calls=0,
               certainty_calls=0,probe_context_prepared_standalone_tokens=0,
               probe_context_reencoded_suffix_tokens=0,forward_wall_seconds=0.,stub_forward_wall_seconds=0.)
    entered, exited, generated = set(), set(), set()
    for e in events:
        k = e['kind']
        if k == 'forward_enter':
            out['forward_attempts'] += 1
            out[e['stream'] + '_actual_input'] += e['input_tokens']
            out[e['phase'] + '_input'] += e['input_tokens']
            out['replayed_context_input'] += e['replayed_context_input']
            entered.add(e['call_id'])
        elif k in ('forward_success', 'forward_failure'):
            if e['call_id'] not in entered or e['call_id'] in exited:
                raise ContractError('unmatched/duplicate forward exit')
            exited.add(e['call_id'])
            out['forward_successes' if k == 'forward_success' else 'forward_failures'] += 1
            out['forward_wall_seconds'] += e.get('duration_seconds',0.)
            if e.get('execution_kind')=='CPU_FORWARD_STUB':
                out['stub_forward_wall_seconds'] += e.get('duration_seconds',0.)
        elif k == 'generated':
            key = (e['request_id'],e['generated_index'])
            if key in generated:
                raise ContractError('duplicate generation debit')
            generated.add(key)
            out[e['stream'] + '_model_generated'] += 1
        elif k == 'text_edit':
            out['main_injected_standalone_tokens'] += e['novel_standalone_tokens']
            out['main_context_touching_novel_tokens'] += e['context_touching_novel_tokens']
            out['reused_generated_marker_chars'] += sum(b-a for a,b in e['reused_spans'])
        elif k == 'gate':
            out['controller_calls'] += 1
            out['gate_draws'] += int(e['draw_index'] is not None)
        elif k == 'probe_rng':
            out['probe_draws'] += 1
        elif k == 'controller_factory':
            out['controller_factory_calls'] += 1
        elif k in ('certainty','certainty_failure'):
            out['certainty_calls'] += 1
        elif k == 'request' and e['stream']=='probe':
            out['probe_context_prepared_standalone_tokens'] += len(e['probe_context_standalone_IDs'])
            out['probe_context_reencoded_suffix_tokens'] += e['probe_context_suffix_tokens']
    out['unclosed_forward_attempts'] = len(entered - exited)
    out['total_actual_input'] = out['main_actual_input'] + out['probe_actual_input']
    out['total_generated'] = out['main_model_generated'] + out['probe_model_generated']
    out['main_budget_debit_candidate'] = out['main_model_generated']
    out['G_main'] = out['main_model_generated']
    out['I_main'] = out['main_injected_standalone_tokens']
    out['G_probe'] = out['probe_model_generated']
    out['G_total'] = out['G_main'] + out['G_probe']
    out['G_plus_I'] = out['G_total'] + out['I_main']
    out['replayed_context_input_is_subset_of_prefill_not_extra'] = True
    return out


class MainAccount:
    """Matched G_main/I_main origin ledger. Scientific L = G_main only.

    Debit all predicted main IDs, even stripped/discarded ones. New literal
    runs use standalone encoding (not net representation expansion). A saved
    generated stop marker can fund the same appended marker exactly once.
    Retokenization-only ID changes cause no new generation debit or refund.
    """
    def __init__(self, tokenizer, prompt, journal, qid, budget=16384):
        self.tok, self.initial, self.text = tokenizer, prompt, prompt
        self.qid, self.journal, self.budget = qid, journal, budget
        self.generated = self.injected = 0
        self.credit = None
        self.last_raw_ids = tokenizer.encode(prompt, add_special_tokens=False)
        self.visible_ids = list(self.last_raw_ids)

    @property
    def debit(self):
        return self.generated

    def require(self, n=1):
        if self.debit + n > self.budget:
            raise JobStop('MAX_NEW_TOKENS')

    def generated_one(self):
        self.require()
        self.generated += 1

    def representation(self, text):
        encoded = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        return list(encoded['input_ids']), [list(x) for x in encoded['offset_mapping']]

    def reconcile(self, text):
        if not text.startswith(self.initial):
            raise ContractError('INITIAL_PROMPT_TEXT_CHANGED')
        before = self.text
        before_ids = self.tok.encode(before, add_special_tokens=False)
        after_ids, offsets = self.representation(text)
        n = common_prefix(before, text)
        suffix = 0
        while suffix < min(len(before)-n, len(text)-n) and before[-suffix-1] == text[-suffix-1]:
            suffix += 1
        end = len(text)-suffix
        literal = text[n:end]
        reused = []
        credit = self.credit
        # Author appends continuation or closure. Only a proved generated stop
        # marker is reusable, never arbitrary matching text or an old credit.
        if credit and literal and credit['marker'] in literal:
            a = n + literal.index(credit['marker'])
            reused = [[a, a+len(credit['marker'])]]
        novel = []
        cursor = n
        for a,b in reused:
            if cursor < a:
                novel.append([cursor,a])
            cursor = b
        if cursor < end:
            novel.append([cursor,end])
        parts = [dict(start=a,end=b,text=text[a:b],ids=self.tok.encode(text[a:b],add_special_tokens=False)) for a,b in novel]
        charge = sum(len(p['ids']) for p in parts)
        # I_main is charged as input/compute, never deducted from G_main.
        touching = sum(any(a < d and b > c for c,d in novel) for a,b in offsets)
        self.journal.add('text_edit', question=self.qid, before_text=before, after_text=text,
            before_ids=before_ids, after_ids=after_ids, after_offsets=offsets,
            raw_cached_prefix_ids=self.last_raw_ids, physical_LCP=common_prefix(self.last_raw_ids, after_ids),
            representation_LCP=common_prefix(before_ids, after_ids), deleted_span=[n,len(before)-suffix],
            inserted_span=[n,end], reused_spans=reused, generated_marker_credit=credit,
            novel_parts=parts, novel_standalone_tokens=charge, context_touching_novel_tokens=touching,
            net_visible_id_delta=len(after_ids)-len(before_ids), refund=0,
            cache_action='discard previous request cache; fresh full prefill; no free KV reuse',
            cumulative_main_debit=self.debit,
            visible_main_reencoded_history_ids=self.tok.encode(text[len(self.initial):],add_special_tokens=False),
            formal_L_status='FROZEN_G_main_ONLY_etcrc_matched_greedy_b16384_v2')
        self.injected += charge
        self.text, self.visible_ids = text, after_ids
        # A probe may observe a transition but cannot duplicate a consumed credit.
        if literal or before != text:
            self.credit = None

    def response(self, prompt, ids, visible, full, stop_marker):
        self.text = prompt + visible
        self.visible_ids = self.tok.encode(self.text, add_special_tokens=False)
        self.last_raw_ids = self.tok.encode(prompt, add_special_tokens=False) + list(ids)
        self.credit = None
        if stop_marker and full[len(visible):].startswith(stop_marker):
            self.credit = dict(marker=stop_marker, source_generated_ids=list(ids),
                source_stop_char_span=[len(visible),len(visible)+len(stop_marker)],
                source_generated_text=full, visible_returned_text=visible,
                raw_ids_equal_reencoded_text=list(ids)==self.tok.encode(full,add_special_tokens=False))


def choose(logits, stream, *, probe=False,top_logprobs=5):
    """Explicit float32 CPU sampler. Native CUDA/vLLM bitwise equality unknown."""
    x = logits.detach().float().cpu()
    if x.ndim != 1 or torch.isnan(x).any() or torch.isposinf(x).any() or not torch.isfinite(x).any():
        raise ContractError('INVALID_LOGIT_SUPPORT')
    row, draw = None, None
    if not probe:
        return int(torch.argmax(x)), row, draw
    logps = torch.log_softmax(x, dim=0)
    probs = torch.softmax(x, dim=0)
    u = stream.uniform()
    cumulative = torch.cumsum(probs, 0)
    index = int(torch.searchsorted(cumulative, torch.tensor(u), right=True))
    if index >= len(x):
        index = int(torch.nonzero(probs > 0)[-1])
    draw = dict(draw_index=stream.draws-1, u=u, sampled_token=index,
                CDF_low=0. if index==0 else float(cumulative[index-1]),CDF_high=float(cumulative[index]),
                sampled_logprob=float(logps[index]),roundoff_fallback=u>=float(cumulative[-1]),
                sampler='full float32 softmax/cumsum, ascending token ID, searchsorted(right=True)')
    # Stable ID order resolves ties. Sampled entry inserted first, as in vLLM.
    ranked = torch.argsort(logps, descending=True, stable=True)[:top_logprobs].tolist()
    row = {index:SimpleNamespace(logprob=float(logps[index]))}
    row.update({i:SimpleNamespace(logprob=float(logps[i])) for i in ranked})
    return index, row, draw


def replay_rng(events):
    streams = {}
    for e in events:
        if e['kind']=='rng_initial':
            r = Stream(*e['identity'][1:])
            r.restore(e)
            streams[e['question'],e['stream']] = r
        elif e['kind'] in ('gate','probe_rng'):
            kind = 'gate' if e['kind']=='gate' else 'probe'
            r = streams[e['question'],kind]
            u = r.uniform()
            if r.draws-1 != e['draw_index'] or u != e['u']:
                raise ContractError('RNG_REPLAY_MISMATCH')
            if kind=='gate' and (u<e['p']) != e['mask']:
                raise ContractError('GATE_REPLAY_MISMATCH')
            if kind=='probe' and not e['roundoff_fallback'] and not e['CDF_low'] <= u < e['CDF_high']:
                raise ContractError('PROBE_CDF_INTERVAL_MISMATCH')
    return {q+'/'+s:r.snapshot() for (q,s),r in streams.items()}


class InjectedHFGenerate:
    """Real HF forward/DynamicCache call path, default large-model refusal.

    No constructor model loading. No .generate() / generation_config defaults.
    No callbacks with arbitrary code in task JSON; this class has no task server.
    """
    def __init__(self, model, tokenizer, *, journal=None, budget=16384,
                 total_generated_limit=32768, forward_limit=32768, input_limit=2000000,
                 main_prefix_limit=16384, clock=time.monotonic, seconds_limit=600,
                 forward_authorizer=None, cancel_check=None):
        is_stub = getattr(model, '_baseline58_cpu_forward_stub', False)
        if not is_stub and not callable(forward_authorizer):
            raise PermissionError('REAL_MODEL_AND_GPU_ADMISSION_HOLD')
        self.device = getattr(model,'device',None)
        if is_stub and self.device != torch.device('cpu'):
            raise PermissionError('CPU_FORWARD_STUB_REQUIRED')
        if not is_stub:
            if (getattr(model.config,'model_type',None)!='qwen2' or
                self.device is None or self.device.type!='cuda' or
                getattr(model,'dtype',None)!=torch.bfloat16 or model.training or
                any(p.requires_grad for p in model.parameters())):
                raise PermissionError('SUPPLIED_QWEN2_BF16_CUDA_EVAL_REQUIRED')
        if model.config._attn_implementation != 'eager':
            raise ContractError('eager required')
        self.forward_authorizer = None if is_stub else forward_authorizer
        self.is_stub = is_stub
        self.cancel_check = cancel_check
        self.model, self.tok = model, tokenizer
        self.journal = journal if journal is not None else Journal()
        self.budget = budget
        self.limits = dict(total_generated_limit=total_generated_limit,forward_limit=forward_limit,
                           input_limit=input_limit,main_prefix_limit=main_prefix_limit)
        self.clock, self.deadline = clock, clock()+seconds_limit
        self.accounts, self.stopped, self.requests, self.streams = {}, {}, 0, {}
        self.last_input = {}
        self.prefill_previous = {}
        self._prefill_chunk = False
        self._prediction_used = True
        self.live_caches = {}

    def register(self, qid, prompt, seed=2026110401, prompt_ids=None):
        if qid in self.accounts:
            raise ContractError('duplicate question')
        if prompt_ids is not None and self.tok.encode(prompt,add_special_tokens=False) != list(prompt_ids):
            raise ContractError('SEALED_INITIAL_PROMPT_ID_ROUNDTRIP_MISMATCH')
        self.accounts[qid] = MainAccount(self.tok, prompt, self.journal, qid, self.budget)
        for kind in ('gate','probe'):
            s = Stream(seed, 'CGRS_MATCHED_HF_V1' if getattr(self,'method','CGRS')=='CGRS' else getattr(self,'method','CGRS')+'_MATCHED_CAMPAIGN_V1', qid, getattr(self,'method','CGRS'), kind)
            self.streams[qid,kind] = s
            self.journal.add('rng_initial', question=qid, stream=kind, **s.snapshot())

    def _guard(self, qid, input_tokens=0):
        if qid in self.stopped:
            raise JobStop(self.stopped[qid])
        if self.accounts[qid].generated>=self.accounts[qid].budget:
            self.stopped[qid]='MAX_NEW_TOKENS'
            self.journal.add('job_stop',question=qid,reason='MAX_NEW_TOKENS')
            raise JobStop('MAX_NEW_TOKENS')
        t = self.journal.cost() if hasattr(self.journal,'cost') else totals(self.journal.events)
        reason = None
        if self.clock() >= self.deadline or self.cancel_check is not None and self.cancel_check():
            reason = 'ENGINEERING_WALLTIME_INTERRUPTED'
        elif t['total_generated'] >= self.limits['total_generated_limit']:
            reason = 'ENGINEERING_TOTAL_GENERATED_LIMIT'
        elif t['main_model_generated'] >= self.limits['main_prefix_limit']:
            reason = 'ENGINEERING_MAIN_PREFIX_LIMIT'
        elif t['forward_attempts'] >= self.limits['forward_limit']:
            reason = 'ENGINEERING_FORWARD_LIMIT'
        elif t['total_actual_input'] + input_tokens > self.limits['input_limit']:
            reason = 'ENGINEERING_INPUT_LIMIT'
        if reason:
            self.stopped[qid] = reason
            self.journal.add('job_stop', question=qid, reason=reason)
            raise JobStop(reason)

    def bind(self, probability, token_ids, qid):
        # The author only constructs this callback for certainty > delta.
        p, ids = float(probability), tuple(token_ids)
        if not 0 <= p <= 1 or not math.isfinite(p):
            raise ContractError('INVALID_GATE_PROBABILITY')
        rng = self.streams[qid,'gate']
        self.journal.add('controller_factory',question=qid,p=p,token_ids=list(ids),
                         RNG_drawn=False,scope='author creates even when the pending request is probe')
        def processor(input_ids, scores):
            u = rng.uniform()
            event = dict(question=qid,p=p,u=u,draw_index=rng.draws-1,mask=u<p,
                         raw_top1=int(torch.argmax(scores)), token_ids=list(ids))
            if u < p:
                scores.index_fill_(0,torch.tensor(ids,dtype=torch.long,device=scores.device),-float('inf'))
            self.journal.add('gate', **event)
            return scores
        return processor

    def _forward(self, qid, stream, prefix, cache, start, request_id):
        self._guard(qid,len(prefix)-start)
        # Trusted Python caller owns model/UUID/resource/one-time SHA admission.
        # No callback is read from job JSON. Reject before any CUDA allocation.
        if self.forward_authorizer is not None:
            allowed = self.forward_authorizer(dict(question=qid,stream=stream,request_id=request_id,
                input_tokens=len(prefix)-start,cache_position_start=start,prefix_length=len(prefix),prediction_used=self._prediction_used))
            if allowed is not True:
                raise PermissionError('CALLER_FORWARD_AUTHORIZATION_DENIED')
            if not torch.cuda.is_initialized():
                raise PermissionError('CALLER_MUST_SUPPLY_PRELOADED_MODEL_AND_EXISTING_CUDA_CONTEXT')
        ids = torch.tensor([prefix[start:]],dtype=torch.long,device=self.device)
        positions = torch.arange(start,len(prefix),dtype=torch.long,device=self.device)
        previous = self.last_input.get((qid,stream), [])
        prior = self.prefill_previous.get(request_id,previous)
        reuse = max(0,common_prefix(prior,prefix)-start) if self._prefill_chunk or start==0 else 0
        event = self.journal.add('forward_enter',call_id=len(self.journal.events),request_id=request_id,
            question=qid,stream=stream,phase='prefill' if self._prefill_chunk or start==0 else 'incremental',
            prefill_chunk=self._prefill_chunk,prediction_used=self._prediction_used,
            input_tokens=ids.numel(),input_shape=list(ids.shape),input_ids=ids[0].tolist(),
            execution_kind='CPU_FORWARD_STUB' if self.is_stub else 'CALLER_AUTHORIZED_LRM',
            position_ids=positions.tolist(),cache_position=positions.tolist(),attention_length=len(prefix),
            cache_before=cache.get_seq_length(),logits_to_keep=1,replayed_context_input=reuse)
        started = time.monotonic()
        try:
            with torch.inference_mode():
                out = self.model(input_ids=ids,attention_mask=torch.ones((1,len(prefix)),dtype=torch.long,device=self.device),
                    position_ids=positions.unsqueeze(0),cache_position=positions,past_key_values=cache,
                    use_cache=True,return_dict=True,logits_to_keep=1)
            cache = out.past_key_values
            if not self.is_stub: torch.cuda.synchronize(self.device)
            if out.logits.shape != (1,1,self.model.config.vocab_size):
                raise ContractError('HF_LOGIT_SHAPE')
            lengths = [int(layer.keys.shape[-2]) for layer in cache.layers]
            if lengths != [len(prefix)] * self.model.config.num_hidden_layers:
                raise ContractError('HF_CACHE_LENGTH')
            self.journal.add('forward_success',call_id=event['call_id'],cache_after=cache.get_seq_length(),
                layer_lengths=lengths,logit_dtype=str(out.logits.dtype),logit_shape=list(out.logits.shape),
                duration_seconds=time.monotonic()-started,
                execution_kind='CPU_FORWARD_STUB' if self.is_stub else 'CALLER_AUTHORIZED_LRM')
            self.last_input[qid,stream] = list(prefix)
            return out.logits[0,-1].detach().clone(),cache
        except BaseException as error:
            self.journal.add('forward_failure',call_id=event['call_id'],error=type(error).__name__,message=str(error),
                duration_seconds=time.monotonic()-started,
                execution_kind='CPU_FORWARD_STUB' if self.is_stub else 'CALLER_AUTHORIZED_LRM')
            raise

    def one(self, qid, prompt, params, stream):
        account = self.accounts[qid]
        request_id = self.requests
        self.requests += 1
        ids, rows, full, visible, marker, stop_reason = [], [], '', '', None, 'REQUEST_MAX_TOKENS'
        prefix = self.tok.encode(prompt,add_special_tokens=False)
        processors = getattr(params,'logits_processors',None) or []
        cache = None
        try:
            self._guard(qid)
            if type(params.max_tokens) is not int or params.max_tokens < 1:
                raise ContractError('EMPTY_OR_INVALID_GENERATION_REQUEST')
            if stream == 'probe':
                if not prompt.endswith(INDUCER) or processors or ((params.temperature,params.top_p)!=(1.,1.) or params.logprobs not in (1,5)):
                    raise ContractError('NATIVE_PROBE_CONTRACT')
                if params.max_tokens > 20:
                    raise ContractError('NATIVE_PROBE_MAX20')
                account.reconcile(prompt[:-len(INDUCER)])
            else:
                if (params.temperature,params.top_p)!=(0.,1.):
                    raise ContractError('MATCHED_MAIN_MUST_BE_GREEDY')
                account.reconcile(prompt)
            if getattr(params,'repetition_penalty',1.) != 1.:
                raise ContractError('NO_EXTRA_REPETITION_PENALTY')
            if not prefix or any(not 0<=i<self.model.config.vocab_size for i in prefix):
                raise ContractError('INPUT_IDS_OUTSIDE_MODEL_VOCAB')
            request_max = params.max_tokens if stream=='probe' else min(params.max_tokens,account.budget-account.generated)
            if request_max <= 0: raise JobStop('MAX_NEW_TOKENS')
            if len(prefix) + request_max > min(32768,self.model.config.max_position_embeddings):
                raise ContractError('CONTEXT_LIMIT')
            self.journal.add('request',question=qid,stream=stream,request_id=request_id,
                prompt_text=prompt,prompt_ids=prefix,max_tokens=request_max,author_requested_max=params.max_tokens,
                temperature=params.temperature,top_p=params.top_p,stop=list(params.stop or []),
                cache_policy='FRESH_PREFILL',probe_context_only_literal=INDUCER if stream=='probe' else None,
                probe_context_LCP=common_prefix(account.visible_ids,prefix) if stream=='probe' else None,
                probe_context_standalone_IDs=self.tok.encode(INDUCER,add_special_tokens=False) if stream=='probe' else [],
                probe_context_suffix_tokens=len(prefix)-common_prefix(account.visible_ids,prefix) if stream=='probe' else 0,
                probe_rewritten_main_tail=len(account.visible_ids)-common_prefix(account.visible_ids,prefix) if stream=='probe' else 0,
                context_cost_columns_are_subsets_not_additional_input=True)
            # Exact post-reencoding request bound. Reject whole job before any
            # forward; never shorten native probe, quota or scientific budget.
            engineering_cap=12000 if stream=='probe' else 18000
            extent=len(prefix)+request_max
            self.journal.add('context_admission',question=qid,stream=stream,request_id=request_id,
                input_tokens=len(prefix),requested_new_tokens=request_max,extent=extent,
                engineering_cap=engineering_cap,admitted=extent<=engineering_cap,
                G_main_already=account.generated,scientific_main_budget=account.budget,
                native_request_not_clipped=True)
            if extent>engineering_cap:raise JobStop('ENGINEERING_CONTEXT_CAPACITY')
            cache = DynamicCache(config=self.model.config)
            self.live_caches[request_id] = cache
            if hasattr(self.model,'begin_request'):
                self.model.begin_request(qid,stream,request_id)
            for step in range(request_max):
                self._guard(qid)
                if stream == 'main':
                    account.require()
                before = prefix + ids
                if step==0 and len(before)>512:
                    self.prefill_previous[request_id]=list(self.last_input.get((qid,stream),[]))
                    self._prefill_chunk=True
                    try:
                        for chunk_start in range(0,len(before),128):
                            chunk_end=min(chunk_start+128,len(before))
                            self._prediction_used=chunk_end==len(before)
                            raw,cache=self._forward(qid,stream,before[:chunk_end],cache,chunk_start,request_id)
                    finally:
                        self._prefill_chunk=False;self._prediction_used=True
                        self.prefill_previous.pop(request_id,None)
                else:
                    raw,cache = self._forward(qid,stream,before,cache,0 if step==0 else len(before)-1,request_id)
                if self.clock()>=self.deadline or self.cancel_check is not None and self.cancel_check():
                    raise JobStop('ENGINEERING_WALLTIME_INTERRUPTED')
                self.live_caches[request_id] = cache
                scores = raw.clone()
                if stream == 'main':
                    # Call every active processor once per processed token, even
                    # for raw top1 outside the 14 IDs. No mask on probe.
                    for proc in processors:
                        scores = proc(ids,scores)
                def finite_json(x):
                    return '-inf' if x==-math.inf else '+inf' if x==math.inf else x
                top_ids=torch.topk(raw,5).indices.tolist()
                self.journal.add('logit_diagnostic',question=qid,stream=stream,request_id=request_id,step=step,
                    raw_dtype=str(raw.dtype),raw_top5=[[i,float(raw[i])] for i in top_ids],
                    target14=[[i,finite_json(float(raw[i])),finite_json(float(scores[i]))] for i in getattr(self,'diagnostic_ids',IDS)],
                    raw_top1=int(torch.argmax(raw)),processed_top1=int(torch.argmax(scores)),
                    mask_applied=bool(torch.isneginf(scores[list(getattr(self,'diagnostic_ids',IDS))]).any()) if stream=='main' else False)
                token,row,draw = choose(scores,self.streams[qid,'probe'],probe=stream=='probe',top_logprobs=params.logprobs or 5)
                if stream == 'main':
                    account.generated_one()
                if draw is not None:
                    self.journal.add('probe_rng',question=qid,request_id=request_id,**draw)
                    rows.append(row)
                ids.append(token)
                self.journal.add('generated',question=qid,stream=stream,request_id=request_id,
                    generated_index=step,token_id=token,raw_top1=int(torch.argmax(raw)),
                    processed_top1=int(torch.argmax(scores)),
                    returned_logprobs=None if row is None else rows_json([row])[0],
                    main_debit_candidate=account.debit)
                full = decode(self.tok,ids)
                visible = full
                if token == 151643:
                    stop_reason = 'EOS'
                    marker = self.tok.eos_token
                    visible = full[:-len(marker)] if full.endswith(marker) else full
                    break
                hits = [(full.find(s),j,s) for j,s in enumerate(params.stop or []) if s and s in full]
                if hits:
                    at,_,marker = min(hits)
                    visible,stop_reason = full[:at],'INTERNAL_STOP_STRING'
                    break
            if stream == 'main':
                account.response(prompt,ids,visible,full,marker)
                if stop_reason == 'EOS':
                    self.stopped[qid] = 'EOS'
            self.journal.add('response',question=qid,stream=stream,request_id=request_id,
                token_ids=ids,decoded_generated_text=full,returned_text=visible,stop_marker=marker,
                stop_reason=stop_reason,discarded_probe=stream=='probe',
                returned_logprobs=rows_json(rows),
                visible_main_IDs=account.visible_ids,main_debit_candidate=account.debit)
            return SimpleNamespace(request_id=str(request_id),outputs=[SimpleNamespace(text=visible,token_ids=ids,
                logprobs=rows if stream=='probe' else None,finish_reason=stop_reason,stop_reason=marker)])
        except BaseException as error:
            self.stopped[qid] = str(error)
            self.journal.add('request_failure',question=qid,stream=stream,request_id=request_id,
                error=type(error).__name__,message=str(error),partial_generated_ids=ids,
                partial_text=decode(self.tok,ids),rows=rows_json(rows))
            raise
        finally:
            # Drop request KV only. Never empty_cache, unload, or move the model.
            self.live_caches.pop(request_id,None)
            cache = None

    def snapshot(self):
        return dict(cost=totals(self.journal.events),stopped=dict(self.stopped),
            rng_final={q+'/'+s:r.snapshot() for (q,s),r in self.streams.items()},
            main_accounts={q:dict(main_generated=a.generated,main_injected=a.injected,
                debit_candidate=a.debit,visible_ids=a.visible_ids,text=a.text,
                independently_retokenized_history_ids=self.tok.encode(a.text[len(a.initial):],add_special_tokens=False))
                for q,a in self.accounts.items()},formal_L_status='FROZEN_G_main_ONLY_etcrc_matched_greedy_b16384_v2',
                execution_kind='CPU_FORWARD_STUB' if self.is_stub else 'CALLER_AUTHORIZED_LRM',
                GPU_admitted=not self.is_stub and totals(self.journal.events)['forward_attempts']>0)


class ObserveAuthorQuota(ast.NodeTransformer):
    def visit_Assign(self,node):
        node = self.generic_visit(node)
        if any(isinstance(t,ast.Name) and t.id=='current_generated_thinking_tokens' for t in node.targets):
            observer = ast.parse("_observe_quota(state['question_data']['problem'], state['generated_thinking_history'], current_generated_thinking_tokens)").body[0]
            return [node,ast.copy_location(observer,node)]
        if any(isinstance(t,ast.Name) and t.id=='final_results' for t in node.targets):
            observer=ast.parse('_observe_terminal(questions_state)').body[0]
            return [node,ast.copy_location(observer,node)]
        return node


class AuthorHFHarness(Harness):
    """Execute the already-reviewed official main against injected HF engine."""
    def __init__(self, tokenizer, cases, backend):
        # Reuse the author's extracted main, not the old CPU-only constructor's
        # CUDA-state guard. Model/forward authority remains in the supplied gate.
        if len({c['id'] for c in cases})!=len(cases):
            raise ContractError('duplicate fixture/question ID')
        self.tok,self.cases = tokenizer,copy.deepcopy(cases)
        self.outputs,self.iterations = [],0
        self._last_progress=None;self.terminal_states=[]
        self.backend = backend
        for case in cases:
            self.backend.register(case['id'],self.matched_prompt({'problem':case['id']}),prompt_ids=case['prompt_ids'])

    def guard(self):
        self.iterations+=1
        cost=totals(self.backend.journal.events)
        progress=(cost['forward_attempts'],cost['G_main'],cost['G_probe'],
            tuple((q,a.injected,len(a.text)) for q,a in self.backend.accounts.items()))
        if self._last_progress==progress:
            raise JobStop('ENGINEERING_NO_PROGRESS')
        self._last_progress=progress

    def observe_terminal(self,states):
        self.terminal_states=[dict(question_id=v['question_data']['problem'],state=v['state'],
            too_long=v.get('too_long',0),error_message=v.get('error_message'),thinking_steps=v.get('thinking_steps'),
            retokenized_thinking_tokens=len(self.tok.encode(v['generated_thinking_history'],add_special_tokens=False)),
            output=v.get('output_dict')) for v in states.values()]

    def bind(self, probability, ids, question):
        return self.backend.bind(probability,ids,question)

    def generate(self,prompts,parameters,use_tqdm=False):
        if isinstance(parameters,Params):
            parameters = [parameters]*len(prompts)
        outputs = []
        for prompt,param in zip(prompts,parameters,strict=True):
            q = next((c['id'] for c in self.cases if prompt.startswith(self.matched_prompt({'problem':c['id']}))),None)
            if q is None:
                raise ContractError('UNSEALED_INITIAL_PROMPT_OR_WARMUP')
            outputs.append(self.backend.one(q,prompt,param,'probe' if param.logprobs is not None else 'main'))
        return outputs

    def observe_quota(self,qid,history,count):
        actual = len(self.tok.encode(history,add_special_tokens=False))
        if count != actual:
            raise ContractError('AUTHOR_QUOTA_OBSERVATION_MISMATCH')
        self.backend.journal.add('author_thinking_quota',question=qid,history_text=history,
            retokenized_history_tokens=count,quota=9830,budget_candidate=self.backend.accounts[qid].debit)

    def question_rows(self):
        # Matched runtime keeps gold entirely outside the decoding state machine.
        # The resident evaluation owner grades only after the path terminates.
        return [dict(problem=c['id'],answer=None)
                for c in self.cases]

    @staticmethod
    @lru_cache(maxsize=8)
    def compiled(source):
        fixed,diff = repair_native_closure(source)
        tree = ast.parse(fixed)
        nodes = [n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in {'main','calculate_certrainty_score'}
            or isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id.startswith(('QWEN_','LLAMA_')) for t in n.targets)]
        outer = OuterWrapper()
        module = ast.fix_missing_locations(ObserveAuthorQuota().visit(outer.visit(ast.Module(body=nodes,type_ignores=[]))))
        return compile(module,'CGRS-official-main-HF-contract-v1','exec'),diff,ast.unparse(module),outer.changes

    def run(self,source,output_dir):
        code,diff,executed,changes=self.compiled(source)
        args = SimpleNamespace(model_name_or_path=self.backend.settings['model'].split('/')[-1],dtype='bfloat16',max_len=16384,
            model_context_len=32768,gpu_memory_utilization=.9,trust_remote_code=False,trial_idx=2026110401,
            dataset_dir='CPU_FORWARD_STUB_ONLY',dataset=getattr(self.backend,'dataset','math'),output_path=str(output_dir),temperature=0.,top_p=1.,
            repetition_penalty=1.,delta=self.backend.settings["evaluation"]["CGRS_delta"],think_ratio=self.backend.settings["think_ratio"],batch_size=8,prob_check_max_tokens=20)
        ns = dict(torch=torch,np=np,math=math,os=getattr(self.backend,"author_os",os),time=time,sys=__import__('sys'),List=List,Dict=Dict,Any=Any,
            LLM=lambda **kw:self,SamplingParams=Params,AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a,**k:self.tok),
            tqdm=NullProgress,read_jsonl=lambda path:self.question_rows(),
            write_jsonl=lambda values,path:self.outputs.extend(copy.deepcopy(values)),_matched_prompt=self.matched_prompt,
            _matched_bind=self.bind,_iteration_guard=self.guard,_observe_quota=self.observe_quota,_observe_terminal=self.observe_terminal)
        exec(code,ns)
        original = ns['calculate_certrainty_score']
        def certainty(rows):
            try:
                value = checked_certainty(rows,original)
                self.backend.journal.add('certainty',value=value,returned_row_widths=[len(r) for r in rows],
                    skipped_first_row=True,normalization_width=len(rows[0]) if rows else None,
                    reduction='original numpy float64 exp/partial entropy/mean/log(width)',clamped=False)
                return value
            except BaseException as error:
                self.backend.journal.add('certainty_failure',error=type(error).__name__,message=str(error),
                    returned_row_widths=[len(r) for r in rows])
                raise
        ns['calculate_certrainty_score'] = certainty
        stream = io.StringIO()
        failure = None
        try:
            ns['print'] = lambda *a, **k: print(*a, file=stream, **k)
            ns['main'](args)
        except BaseException as error:
            failure = dict(type=type(error).__name__,message=str(error))
        real = not self.backend.is_stub
        return dict(schema='baseline58.cgrs_injected_hf.v1',
            observation_type='CALLER_AUTHORIZED_LRM' if real else 'CPU_FORWARD_STUB_NOT_NEURAL',
            author_commit=COMMIT,patch=diff,executed_source=executed,outer_changes=changes,
            native_outputs=self.outputs,native_terminal_states=self.terminal_states,stdout=stream.getvalue(),failure=failure,**self.backend.snapshot(),
            real_LRM_forwards=self.backend.snapshot()['cost']['forward_attempts'] if real else 0,
            new_tiny_model_forwards=0,model_loads_owned_by_backend=0,
            model_loads=0 if not real else 'CALLER_LEDGER_REQUIRED',new_CUDA_initializations_owned_by_backend=0,
            new_CUDA_initializations=0,CUDA_initialized=torch.cuda.is_initialized(),
            scientific_parameters_frozen=True,method_validation_selection_complete=False,grader_or_J_evaluated=False)


def j_reference(correct,G_main,termination):
    if termination not in ('EOS','MAX_NEW_TOKENS','METHOD_TOO_LONG','METHOD_ANSWER_LENGTH_LIMIT','METHOD_CONTEXT_LIMIT'):
        return None
    return int(correct)-.1*G_main/2048

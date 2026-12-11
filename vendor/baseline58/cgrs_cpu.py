"""CGRS author-main CPU harness. No LRM backend or GPU admission is provided.

The author state machine is executed, rather than reimplemented. Its engine is
injected with explicitly scripted synthetic predictions. Native closure repair,
matched initial prompts, and CPU per-question RNG are separately recorded.
"""
import ast
import contextlib
import copy
import difflib
import hashlib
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
from .v2.backend import MockBackend
from .v2.sampling import Stream, sample

IDS = (714,1988,3783,3983,8088,11489,13824,14190,38478,41109,75763,80022,88190,92014)
COMMIT = '27077bbca5a4b08fd3f6503d9e87b5fba7facddd'
INDUCER = '\n**Final Answer**\n\\boxed'
CLOSURE = '\n</think>\n\n'


def sha(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def repair_native_closure(source):
    """Only replace the late-bound inner definition; author RNG stays native."""
    tree = ast.parse(source)
    inner = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'probabilistic_suppress_processor')
    lines = source.splitlines(keepends=True)
    replacement = ' ' * inner.col_offset + 'probabilistic_suppress_processor = _bind_cgrs_probability(suppression_probability, suppress_token_ids)\n'
    patched = ''.join(lines[:inner.lineno-1]) + replacement + ''.join(lines[inner.end_lineno:])
    helper = '''
def _bind_cgrs_probability(probability, token_ids):
    probability, token_ids = float(probability), tuple(token_ids)
    def processor(input_ids, scores):
        random_float = torch.rand(1, device=scores.device).item()
        if random_float < probability:
            ids_on_device = torch.tensor(token_ids, dtype=torch.long).to(scores.device)
            scores.index_fill_(0, ids_on_device, -float('inf'))
        return scores
    return processor

'''
    insertion = patched.index('def calculate_certrainty_score(')
    patched = patched[:insertion] + helper + patched[insertion:]
    compile(patched, 'crgs.binding_fixed.py', 'exec')
    diff = ''.join(difflib.unified_diff(source.splitlines(True), patched.splitlines(True), fromfile='upstream_patched/crgs.py', tofile='crgs.binding_fixed.py'))
    return patched, diff


def author_functions(source, *, torch_module=torch):
    names = {'calculate_certrainty_score', '_bind_cgrs_probability'}
    body = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name in names]
    ns = {'np': np, 'math': math, 'torch': torch_module, 'List': List}
    exec(compile(ast.Module(body=body, type_ignores=[]), 'author-functions', 'exec'), ns)
    return ns


class OuterWrapper(ast.NodeTransformer):
    """Explicit matched outer changes, not changes to the CGRS state machine."""
    def __init__(self):
        self.changes = []

    def visit_Assign(self, node):
        targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
        if 'available_gpus' in targets:
            # The real engine is already owned by the caller. No device discovery
            # or model construction is performed in the isolated author main.
            node.value = ast.List(elts=[ast.Constant("resident")],ctx=ast.Load())
        if 'formatted_prompt' in targets:
            self.changes.append('sealed_initial_prompt')
            node.value = ast.parse('_matched_prompt(question_data)', mode='eval').body
        if any(n in targets for n in ('test_outputs', 'test_generated_text')):
            self.changes.append('remove_unaccounted_warmup')
            return ast.copy_location(ast.Pass(), node)
        return self.generic_visit(node)

    def visit_AugAssign(self, node):
        if isinstance(node.target, ast.Name) and node.target.id == 'formatted_prompt':
            self.changes.append('omit_author_extra_initial_instruction')
            return ast.copy_location(ast.Pass(), node)
        return self.generic_visit(node)

    def visit_If(self, node):
        if any(isinstance(n, ast.Name) and n.id in ('test_outputs','test_generated_text') for n in ast.walk(node.test)):
            return ast.copy_location(ast.Pass(), node)
        return self.generic_visit(node)

    def visit_Call(self, node):
        if isinstance(node.func, ast.Name) and node.func.id == '_bind_cgrs_probability':
            self.changes.append('independent_CPU_gate_stream_not_native_GPU_bitwise')
            node.func.id = '_matched_bind'
            node.args.append(ast.parse("questions_state[q_idx]['question_data']['problem']", mode='eval').body)
        return self.generic_visit(node)

    def visit_While(self, node):
        node = self.generic_visit(node)
        if isinstance(node.test, ast.Name) and node.test.id == 'active_questions_indices':
            node.body.insert(0, ast.parse('_iteration_guard()').body[0])
            self.changes.append('CPU_engineering_iteration_guard')
        return node


class Params:
    def __init__(self, **values):
        self.temperature = 1.0
        self.top_p = 1.0
        self.logprobs = None
        self.stop = []
        self.__dict__.update(values)


class NullProgress:
    def __init__(self, **kwargs): pass
    def update(self, count): pass
    def close(self): pass


class Harness:
    def __init__(self, tokenizer, cases, *, seed=2026110401, max_len=16384):
        if torch.cuda.is_initialized(): raise PermissionError('CPU harness cannot run after CUDA initialization')
        self.tok, self.cases, self.seed, self.max_len = tokenizer, copy.deepcopy(cases), seed, max_len
        if len({c['id'] for c in cases}) != len(cases): raise ValueError('duplicate fixture ID')
        self.events, self.outputs, self.streams, self.positions, self.last_main = [], [], {}, {}, {}
        self.counts = dict(mock_forward_attempts=0, mock_successes=0, mock_model_inputs=0,
            mock_prefill_inputs=0, mock_incremental_inputs=0, main_generated=0, probe_generated=0,
            representation_expansion_debit=0, gate_draws=0, probe_draws=0)
        for case in cases:
            q = case['id']; self.positions[q] = 0
            for stream in ('gate', 'probe'):
                self.streams[q, stream] = Stream(seed, 'CGRS_SYNTHETIC_CPU', q, 'CGRS', stream)
        self.initial_rng = {q+'/'+s: v.snapshot() for (q,s),v in self.streams.items()}
        self.iterations = 0

    def event(self, kind, **data): self.events.append(dict(kind=kind, **data))

    def matched_prompt(self, question):
        case = next(c for c in self.cases if c['id'] == question['problem'])
        return self.tok.decode(case['prompt_ids'], skip_special_tokens=False, clean_up_tokenization_spaces=False)

    def bind(self, probability, ids, question):
        probability, ids = float(probability), tuple(ids)
        stream = self.streams[question, 'gate']
        def processor(input_ids, scores):
            if scores.device.type != 'cpu': raise PermissionError('CPU-only processor')
            u = stream.uniform(); masked = u < probability
            raw = int(torch.argmax(scores))
            if masked: scores.index_fill_(0, torch.tensor(ids, dtype=torch.long), -float('inf'))
            self.counts['gate_draws'] += 1
            self.event('gate', question=question, p=probability, u=u, draw_index=stream.draws-1,
                       mask=masked, raw_top1=raw, raw_top1_in_native_set=raw in ids)
            return scores
        return processor

    def guard(self):
        self.iterations += 1
        if self.iterations > 1000: raise RuntimeError('CPU_ENGINEERING_ITERATION_GUARD')

    def _observe_reencoding(self, question, text):
        after = self.tok.encode(text, add_special_tokens=False)
        before = self.last_main.get(question, after)
        common = 0
        for x,y in zip(before, after):
            if x != y: break
            common += 1
        expansion = max(0, len(after)-len(before))
        self.counts['representation_expansion_debit'] += expansion
        self.event('whole_text_reencode', question=question, before_ids=before, after_ids=after,
            common_prefix_tokens=common, rewritten_old_tokens=len(before)-common,
            rewritten_new_tokens=len(after)-common, positive_expansion=expansion, refund=0,
            literal_injection_accounting='both full ID maps retained; GPU admission must freeze injection accounting')
        self.last_main[question] = list(after)
        return after

    def generate(self, prompts, parameters, use_tqdm=False):
        if isinstance(parameters, Params): parameters = [parameters] * len(prompts)
        result = []
        for prompt, params in zip(prompts, parameters):
            case = next((c for c in self.cases if prompt.startswith(self.matched_prompt({'problem': c['id']}))), None)
            if case is None: raise ValueError('Unsealed prompt or unexpected warmup')
            q = case['id']; index = self.positions[q]; self.positions[q] += 1
            if index >= len(case['steps']): raise RuntimeError('SCRIPTED_FIXTURE_EXHAUSTED')
            step = case['steps'][index]; is_probe = params.logprobs is not None
            if (step['kind'] == 'probe') != is_probe: raise AssertionError('author state/request kind mismatch')
            if is_probe:
                if not prompt.endswith(INDUCER): raise AssertionError('author probe inducer')
                self._observe_reencoding(q, prompt[:-len(INDUCER)])
                if params.temperature != 1 or params.top_p != 1: raise AssertionError('native probe T1/p1')
                if getattr(params, 'logits_processors', None): raise AssertionError('probe must not be masked')
            else:
                self._observe_reencoding(q, prompt)
                if params.temperature != 0 or params.top_p != 1: raise AssertionError('matched main Greedy')
            prefix = self.tok.encode(prompt, add_special_tokens=False)
            ids, rows, cache = [], [], None
            scripted = step.get('probe_logits') if is_probe else self.tok.encode(step['text'], add_special_tokens=False)
            backend = MockBackend(lambda prefix, stream, i: {})
            self.event('request', question=q, kind_in_source=step['kind'], prompt_ids=prefix,
                temperature=params.temperature, top_p=params.top_p, max_tokens=params.max_tokens,
                stop=list(params.stop or []), cache_mode='fresh mock cache per author generate request; not physical GPU proof')
            text = ''
            for item in scripted[:params.max_tokens]:
                call = backend.plan(prefix+ids, cache, 'probe' if is_probe else 'main')
                self.counts['mock_forward_attempts'] += 1
                self.counts['mock_model_inputs'] += call.input_tokens
                self.counts['mock_prefill_inputs'] += call.prefill
                self.counts['mock_incremental_inputs'] += call.incremental
                prediction = backend.predict(call); cache = prediction.cache
                self.counts['mock_successes'] += 1
                self.event('mock_forward', question=q, stream=call.stream, input_tokens=call.input_tokens,
                           prefill=call.prefill, incremental=call.incremental, prefix_sha=sha(list(call.prefix)))
                if is_probe:
                    token, row, draw = sample({int(k):v for k,v in item.items()}, self.streams[q,'probe'], temperature=1., top_p=1., top_logprobs=5)
                    rows.append({k:SimpleNamespace(logprob=v) for k,v in row.items()})
                    self.counts['probe_draws'] += 1
                    self.event('probe_rng', question=q, **draw, sampled_token=token, returned_row=list(row.items()))
                else:
                    scores = torch.full((152064,), -100., dtype=torch.float32)
                    fallback = self.tok.encode('x', add_special_tokens=False)[0]
                    scores[fallback] = 9.; scores[item] = 10.
                    for proc in getattr(params, 'logits_processors', []) or []: scores = proc(ids, scores)
                    token = int(torch.argmax(scores))
                ids.append(token)
                self.counts['probe_generated' if is_probe else 'main_generated'] += 1
                text = self.tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                if token == self.tok.eos_token_id:
                    if text.endswith(self.tok.eos_token): text = text[:-len(self.tok.eos_token)]
                    break
                stop = next((s for s in params.stop or [] if s in text), None)
                if stop:
                    text = text[:text.index(stop)]
                    break
            if not is_probe: self.last_main[q] = prefix+ids
            self.event('response', question=q, stream='probe' if is_probe else 'main', generated_ids=ids,
                returned_text=text, returned_row_widths=[len(row) for row in rows], probe_discarded=is_probe)
            result.append(SimpleNamespace(request_id=f'CPU-{q}-{index}',outputs=[SimpleNamespace(text=text,token_ids=ids,logprobs=rows)]))
        return result

    def run(self, source, output_dir):
        fixed, diff = repair_native_closure(source)
        tree = ast.parse(fixed); transform = OuterWrapper()
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in {'main','calculate_certrainty_score'}
                 or isinstance(n, ast.Assign) and any(isinstance(t,ast.Name) and t.id.startswith(('QWEN_','LLAMA_')) for t in n.targets)]
        module = ast.fix_missing_locations(transform.visit(ast.Module(body=nodes,type_ignores=[])))
        output_dir = Path(output_dir); output_dir.mkdir(parents=True,exist_ok=True)
        args = SimpleNamespace(model_name_or_path='DeepSeek-R1-Distill-Qwen-7B',dtype='bfloat16',max_len=self.max_len,
            model_context_len=32768,gpu_memory_utilization=.9,trust_remote_code=False,trial_idx=self.seed,
            dataset_dir='CPU_FIXTURE_ONLY',dataset='math',output_path=str(output_dir),temperature=0.,top_p=1.,
            repetition_penalty=1.,delta=.9,think_ratio=.6,batch_size=8,prob_check_max_tokens=20)
        ns = dict(torch=torch,np=np,math=math,os=os,time=time,sys=__import__('sys'),List=List,Dict=Dict,Any=Any,
            LLM=lambda **kwargs:self,SamplingParams=Params,AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a,**k:self.tok),
            tqdm=NullProgress,read_jsonl=lambda path:[dict(problem=c['id'],answer='1') for c in self.cases],
            write_jsonl=lambda values,path:self.outputs.extend(copy.deepcopy(values)),
            _matched_prompt=self.matched_prompt,_matched_bind=self.bind,_iteration_guard=self.guard)
        exec(compile(module,'CGRS-author-main-CPU','exec'),ns)
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout): ns['main'](args)
        return dict(schema='baseline58.cgrs_author_main_cpu.v1',observation_type='SYNTHETIC_CPU_NO_LRM',
            author_commit=COMMIT,source_sha256=hashlib.sha256(source.encode()).hexdigest(),
            native_binding_patch=diff,native_binding_fixed_source=fixed,matched_compiled_source=ast.unparse(module),
            outer_changes=transform.changes,outputs=self.outputs,events=self.events,cost=self.counts,
            RNG_initial=self.initial_rng,RNG_final={q+'/'+s:v.snapshot() for (q,s),v in self.streams.items()},
            stdout=stdout.getvalue(),LRM_forwards=0,model_loads=0,CUDA_initialized=torch.cuda.is_initialized(),
            GPU_admitted=False,scientific_parameters_frozen=False,
            limitations=['Mock predictions, not real LRM outputs.','Fresh mocked request caches; physical KV evidence remains separate.',
                         'Author retokenized thought quota preserved; cumulative injection/representation accounting requires explicit GPU admission.',
                         'Independent CPU RNG is not native shared CUDA/vLLM bitwise RNG.'])


def standard_cases(tokenizer):
    one = tokenizer.encode('1',add_special_tokens=False)[0]
    support = [one, tokenizer.eos_token_id, 10, 11, 12, 13]
    probe = [{i:(15. if i==one else -20.) for i in support},
             {i:(15. if i==tokenizer.eos_token_id else -20.) for i in support}]
    return [dict(id=q,prompt_ids=tokenizer.encode(q+'\n<think>\n',add_special_tokens=False),steps=[
        dict(kind='think',text='Compute first.\n\n'),dict(kind='probe',probe_logits=probe),
        dict(kind='think',text='Wait, check the result.\n\n'),dict(kind='probe',probe_logits=probe),
        dict(kind='think',text='Done.</think>'),dict(kind='answer',text='\\boxed{1}'+tokenizer.eos_token)])
        for q in ['CPU_CASE_ALPHA','CPU_CASE_BETA']]

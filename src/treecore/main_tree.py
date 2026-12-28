from collections import OrderedDict

import json

from pathlib import Path

import time

import numpy as np

from .main_experiment import VERSION, select_roots

from .value_dataset import atomic_json, encoded, file_sha, identity, prefix_archive

from .value_collection import PredictionTap, tensor_blob

from .cache_state import export_dynamic_cache, restore_dynamic_cache

from .greedy_stage1 import argmax_action, raw_features, precommit_features, family, ACTION, compact_logit_stats, compact_action, COMPACT_LOGITS

from .math500_policy import grade_math500

from .tree_pilot import finite, terminal, DEN, checked_denominator

def read(p): return json.loads(Path(p).read_text())

def immutable_json(path, value):
    path = Path(path)
    if path.exists():
        if encoded(read(path)) != encoded(value): raise ValueError('Immutable main object changed: ' + str(path))
    else: atomic_json(path, value)

class RAMCacheBank:
    """LRU of CPU tensors, bounded per question and never serialized."""
    def __init__(self, maximum_bytes=8 * 2**30):
        self.maximum_bytes = maximum_bytes; self.rows = OrderedDict(); self.bytes = 0; self.pinned = set()

    def get(self, key):
        if key not in self.rows: return None
        self.rows.move_to_end(key)
        return self.rows[key][0]

    def put(self, key, cache, pin=False):
        state = export_dynamic_cache(cache)
        size = sum(t.numel() * t.element_size() for layer in state['layers'] for t in layer.values())
        if key in self.rows: self.bytes -= self.rows.pop(key)[1]
        if size > self.maximum_bytes: return
        while self.bytes + size > self.maximum_bytes:
            victim = next((k for k in self.rows if k not in self.pinned), None)
            if victim is None: return
            self.bytes -= self.rows.pop(victim)[1]
        self.rows[key] = (state, size); self.bytes += size
        if pin: self.pinned.add(key)

    def clear(self): self.rows.clear(); self.pinned.clear(); self.bytes = 0

class MainTreeDecoder:
    def __init__(self, project, model, tokenizer, protocol, progress, *, device='cuda:0',
                 budget=16384, bank_bytes=8 * 2**30, grader=grade_math500):
        self.project = Path(project); self.model = model; self.tok = tokenizer; self.protocol = protocol
        self.progress = progress; self.device = device; self.budget = budget; self.grader = grader
        self.sr = set(protocol['trigger_ids']); self.eos = set(protocol['eos_ids']); self.close = protocol['close_think_id']
        self.bank = RAMCacheBank(bank_bytes); self.new_tokens = self.calls = self.replay_calls = 0
        self.generation_started = time.monotonic()
        self.version = protocol.get("collection_identity", VERSION)

    def tick(self, replay=False, committed=False):
        self.calls += int(not committed); self.replay_calls += int(replay); self.new_tokens += int(committed)
        self.progress(self.new_tokens, self.calls, self.replay_calls, time.monotonic() - self.generation_started)

    def forward(self, inputs, length, cache=None, replay=False):
        import torch
        result = self.model(input_ids=torch.tensor([inputs], dtype=torch.long, device=self.device),
            attention_mask=torch.ones((1, length), dtype=torch.long, device=self.device),
            past_key_values=cache, use_cache=True, return_dict=True)
        self.tick(replay=replay)
        return result.past_key_values, result.logits[0, -1]

    def recover(self, question, carrier, step, tap):
        """Exactly replay sequential operations if a RAM snapshot is unavailable."""
        prompt = question['prompt_token_ids']; ids = carrier['token_ids']; n = len(prompt) + step
        if not 0 <= step < len(ids): raise ValueError('Recovery is outside a completed carrier')
        archive = self.bank.get(carrier['carrier_id'])
        # At generated step0 the canonical operation is the full prompt prefill,
        # not a single-token GEMM on the final prompt token.
        if step == 0:
            cache, raw = self.forward(prompt, len(prompt), replay=True)
        elif archive is not None and n > 1:
            cache = restore_dynamic_cache(prefix_archive(archive, n - 1), self.device)
            cache, raw = self.forward([(prompt + ids[:step])[-1]], n, cache, replay=True)
        else:
            cache, raw = self.forward(prompt, len(prompt), replay=True)
            forced = set(carrier['forced_steps'])
            for j in range(step):
                d = argmax_action(raw, self.sr, 'Suppress' if j in forced else 'Allow')
                if d['committed_token_id'] != ids[j]: raise ValueError('RAM-free canonical prefix replay changed a Token')
                cache, raw = self.forward([ids[j]], len(prompt) + j + 1, cache, replay=True)
        if cache.get_seq_length() != n: raise ValueError('Restored KV position differs')
        return cache, raw

    def capture(self, folder, raw, tap, step, prompt_length, history, decision):
        import torch
        def aligned(a,b):
            return (a.device==b.device and a.dtype==b.dtype and a.shape==b.shape and
                    a.stride()==b.stride() and a.data_ptr()==b.data_ptr()) or torch.equal(a,b)
        if not aligned(tap.norm_h, tap.head_h) or not aligned(tap.head_logits, raw):
            raise ValueError('Main precommit Hidden/head/Logits alignment failed')
        folder.mkdir(parents=True, exist_ok=False)
        blobs = {}
        compact = bool(self.protocol.get('paper_capture'))
        tensors = [('hidden', tap.norm_h)] if compact else [('hidden', tap.norm_h), ('raw_logits', raw)]
        for name, tensor in tensors:
            b = tensor_blob(folder, name + '.f32.bin', tensor)
            b['file'] = str((folder / b['file']).relative_to(self.project)); blobs[name] = b
        diag = (compact_logit_stats if compact else raw_features)(raw, self.sr, decision)
        if not compact: diag['candidate_raw_logit'] = decision['candidate_raw_logit']
        features = precommit_features(step, self.budget, decision['candidate_token_id'],
            ([e['step'] for e in history], [e['candidate_token_id'] for e in history]), False, diag)
        result = {**blobs, 'features': features, 'logit_features': diag,
            'prediction_input_position': prompt_length + step - 1, 'predicted_token_position': prompt_length + step,
            'cache_file': None, 'cache_sha256': None, 'KV_storage': 'RAM_ONLY_NEVER_SERIALIZED'}
        if compact:
            result['logit_storage'] = COMPACT_LOGITS
        if self.version != VERSION or compact:
            result.update(hidden_source='normalized_precommit_lm_head_input',
                          native_hidden_dtype=str(tap.head_h.dtype),native_logits_dtype=str(raw.dtype))
        immutable_json(folder / 'observation.json', result)
        return result

    def generate(self, question, folder, *, carrier_id, parent=None, step=0, action='Allow', expected_capture=None):
        import torch
        folder = Path(folder); self.generation_started = time.monotonic()
        if (folder / 'outcome.json').exists():
            result = read(folder / 'outcome.json'); receipt = read(folder / 'receipt.json')
            if file_sha(folder / 'outcome.json') != receipt['sha256']: raise ValueError('Completed carrier receipt changed')
            return result
        folder.mkdir(parents=True, exist_ok=False)
        prefix = [] if parent is None else parent['token_ids'][:step]
        if self.close in prefix or any(t in self.eos for t in prefix): raise ValueError('Cannot fork after Thinking/EOS')
        events = [] if parent is None else [e for e in parent['events'] if e['step'] < step]
        before_new, before_calls, before_replay = self.new_tokens, self.calls, self.replay_calls
        prompt = question['prompt_token_ids']; ids = list(prefix); closed = False
        forced = [] if parent is None else [s for s in parent['forced_steps'] if s < step]
        if action == 'Suppress': forced.append(step)
        with torch.inference_mode(), PredictionTap(self.model) as tap, (folder / 'tokens.jsonl').open('x', buffering=1) as trace:
            if parent is None: cache, raw = self.forward(prompt, len(prompt))
            else: cache, raw = self.recover(question, parent, step, tap)
            if expected_capture:
                objects=[('hidden',tap.norm_h)]
                if expected_capture.get('logit_storage')==COMPACT_LOGITS:
                    previous=expected_capture['logit_features']
                    if compact_logit_stats(raw,self.sr,previous)!=previous:
                        raise ValueError('Replayed compact action evidence differs')
                else:
                    objects.append(('raw_logits',raw))
                for name,tensor in objects:
                    b = expected_capture[name]
                    if file_sha(self.project / b['file']) != b['sha256'] or not np.array_equal(
                            np.fromfile(self.project / b['file'], dtype='<f4'), tensor.float().cpu().numpy()):
                        raise ValueError('Restored main Hidden/Logits changed before the fork: ' + name)
            for t in range(step, self.budget):
                d = argmax_action(raw, self.sr, action if t == step else 'Allow')
                force_close = not closed and self.protocol['think_ratio'] is not None and t == int(self.budget * self.protocol['think_ratio']) and d['candidate_token_id'] not in self.eos | {self.close}
                if force_close:
                    d.update(committed_token_id=self.close, committed_raw_logit=float(raw[self.close].item()), forced_think_close=True)
                legal = d['candidate_is_trigger'] and not closed and not force_close
                if t == step and action == 'Suppress' and not legal: raise ValueError('Suppression requires a legal precommit SR18 candidate')
                if legal:
                    if cache.get_seq_length() != len(prompt) + t: raise ValueError('Main pending-candidate cache alignment changed')
                    obs = self.capture(folder / 'events' / f'{len(events):06d}', raw, tap, t, len(prompt), events, d)
                    events.append({'step': t, 'candidate_token_id': d['candidate_token_id'],
                        'trigger_family': family(self.tok, d['candidate_token_id']), 'observation': obs})
                token = d['committed_token_id']; ids.append(token)
                trace.write(json.dumps({'offset': t, 'legal_controller_event': legal, **d,
                    'protocol_version': VERSION, 'action_version': ACTION}) + '\n')
                self.tick(committed=True); closed = closed or token == self.close
                if token in self.eos or t + 1 == self.budget: break
                cache, raw = self.forward([token], len(prompt) + t + 1, cache)
            self.bank.put(carrier_id, cache, pin=parent is None)
            sequence_length = cache.get_seq_length()
        text = self.tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        reason = 'EOS' if ids[-1] in self.eos else 'MAX_NEW_TOKENS'
        result = {'carrier_id': carrier_id, 'question_id': question['question_id'], 'group_id': question['group_id'],
            'parent_carrier_id': None if parent is None else parent['carrier_id'], 'fork_step': step,
            'token_ids': ids, 'forced_steps': forced, 'events': events, 'grade': self.grader(text, question['reference'], reason),
            'termination_reason': reason, 'total_generated_tokens': len(ids), 'new_tokens': self.new_tokens - before_new,
            'model_calls': self.calls - before_calls, 'replay_calls': self.replay_calls - before_replay,
            'cache_sequence_length': sequence_length, 'cache_file': None, 'cache_sha256': None,
            'storage_version': 'NO_DISK_KV_RAM_LRU_V1', 'protocol_version': VERSION, 'action_version': ACTION,
            'max_total_generated_tokens': self.budget, 'action': action, 'future_policy': 'GREEDY_VANILLA',
            'active_seconds': time.monotonic() - self.generation_started, 'directory': str(folder.relative_to(self.project))}
        (folder / 'completion.txt').write_text(text)
        immutable_json(folder / 'outcome.json', result)
        immutable_json(folder / 'receipt.json', {'sha256': file_sha(folder / 'outcome.json')})
        return result

class QuestionTree:
    def __init__(self, project, question, folder, decoder, *, depth=3, root_seed=2026111306, denominator=DEN):
        self.project = Path(project); self.q = question; self.folder = Path(folder); self.decoder = decoder
        self.denominator = checked_denominator(denominator)
        self.depth = depth; self.root_seed = root_seed; self.states = {}; self.edges = {}; self.carriers = {}
        self.features = {}; self.visited = set()
        self.folder.mkdir(parents=True, exist_ok=True)
        immutable_json(self.folder / 'question.json', question)

    def state(self, carrier, event):
        step = event['step']; prefix = carrier['token_ids'][:step]
        key = identity(VERSION,'physical_state',self.q['group_id'],self.q['prompt_token_ids'],prefix,self.decoder.budget) if self.decoder.version == VERSION else identity(self.decoder.version, 'physical_state', self.q['question_id'], self.q['group_id'], self.q['prompt_token_ids'], prefix, [(e['step'],e['candidate_token_id']) for e in carrier['events'] if e['step'] < step], self.decoder.budget)
        if key not in self.states:
            n = {'node_id': key, 'question_id': self.q['question_id'], 'group_id': self.q['group_id'],
                'carrier_id': carrier['carrier_id'], 'step': step, 'candidate_token_id': event['candidate_token_id'],
                'trigger_family': event['trigger_family'], 'prefix_sha256': identity(self.q['prompt_token_ids'], prefix)}
            self.states[key] = n; immutable_json(self.folder / 'states' / (key + '.json'), n)
        return key

    def expand(self, node, h):
        if h == 0 or (node, h) in self.visited: return
        self.visited.add((node, h)); n = self.states[node]; parent = self.carriers[n['carrier_id']]
        event = next(e for e in parent['events'] if e['step'] == n['step']); obs = event['observation']
        if node not in self.features:
            self.features[node] = {'node_id': node, 'question_id': self.q['question_id'], 'group_id': self.q['group_id'],
                'partition': self.q['partition'], **obs, 'available_remaining_depths': []}
        for action in 'AS':
            if (node, action) not in self.edges:
                carrier = parent
                empty_support = obs['logit_features']['suppression_alternative_id'] == n['candidate_token_id']
                if action == 'S' and not empty_support:
                    cid = identity(self.decoder.version, 'Suppress', node)
                    carrier = self.decoder.generate(self.q, self.folder / 'carriers' / cid, carrier_id=cid,
                        parent=parent, step=n['step'], action='Suppress', expected_capture=obs)
                    self.carriers[cid] = carrier
                nxt = next((e for e in carrier['events'] if e['step'] > n['step']), None)
                target = None if nxt is None else self.state(carrier, nxt)
                edge = {'source_node_id': node, 'action': action, 'carrier_id': carrier['carrier_id'],
                    'effective_action': 'A' if empty_support else action,
                    'fallback_reason': 'EMPTY_NON_TRIGGER_LOGITS' if empty_support and action=='S' else None,
                    'destination_node_id': target, 'local_tokens': (len(carrier['token_ids']) if nxt is None else nxt['step']) - n['step'],
                    'terminal_correct': carrier['grade']['correct'] if nxt is None else None,
                    'terminal_reason': carrier['termination_reason'] if nxt is None else None}
                self.edges[node, action] = edge
                immutable_json(self.folder / 'edges' / (node + '_' + action + '.json'), edge)
            edge = self.edges[node, action]
            if edge['destination_node_id'] is not None: self.expand(edge['destination_node_id'], h - 1)

    def baseline(self, node):
        n = self.states[node]; c = self.carriers[n['carrier_id']]
        return terminal(c['grade']['correct'], len(c['token_ids']) - n['step'], c['carrier_id'],
                        denominator=self.denominator)

    def enumerate(self, node, h):
        if h == 0:
            v = self.baseline(node)
            return [{'actions': '', 'R': v['R'], 'L': v['L'], 'carrier_id': v['carrier_id']}]
        paths = []
        for action in 'AS':
            e = self.edges[node, action]
            tails = self.enumerate(e['destination_node_id'], h - 1) if e['destination_node_id'] else [
                {'actions': '', 'R': e['terminal_correct'], 'L': 0, 'carrier_id': e['carrier_id']}]
            paths.extend({**p, 'actions': action + p['actions'], 'L': p['L'] + e['local_tokens']} for p in tails)
        return paths

    def collect(self):
        cid = identity(VERSION,'Vanilla',self.q['group_id']) if self.decoder.version == VERSION else identity(self.decoder.version, 'Vanilla', self.q['group_id'], self.q['question_id'], self.q['prompt_token_ids'])
        vanilla = self.decoder.generate(self.q, self.folder / 'carriers' / cid, carrier_id=cid)
        self.carriers[cid] = vanilla
        end = vanilla['token_ids'].index(self.decoder.close) if self.decoder.close in vanilla['token_ids'] else len(vanilla['token_ids'])
        end = vanilla.get('thinking_content_tokens', end)
        selected, missing = select_roots(vanilla['events'], end, question_id=self.q['question_id'], seed=self.root_seed)
        roots = []
        for e in selected:
            node = self.state(vanilla, e)
            root = {'root_id': identity(self.decoder.version, 'root', self.q['group_id'], node), 'node_id': node,
                'question_id': self.q['question_id'], 'group_id': self.q['group_id'], 'partition': self.q['partition'],
                'difficulty_level': self.q['difficulty_level'], 'step': e['step'], 'band': e['band']}
            roots.append(root); self.expand(node, self.depth)
        memo = {}; labels = []; values = []; paths = []
        for root in roots:
            for h in range(1, self.depth + 1):
                v = finite(root['node_id'], h, self.baseline, lambda n, a: self.edges[n, a], memo,
                           denominator=self.denominator)
                options = self.enumerate(root['node_id'], h)
                best = min(options, key=lambda p: (-(self.denominator * p['R'] - p['L']), p['actions']))
                if (best['R'], best['L'], list(best['actions'])) != (v['V']['R'], v['V']['L'], v['V']['actions']):
                    raise ValueError('Exhaustive main paths disagree with DP')
                for p in options:
                    carrier = self.carriers[p['carrier_id']]
                    if (p['R'], p['L']) != (carrier['grade']['correct'], len(carrier['token_ids']) - root['step']):
                        raise ValueError('Main path/complete-carrier Token accounting mismatch')
                    paths.append({'root_id': root['root_id'], 'depth_limit': h, 'actual_actions': p['actions'],
                        'carrier_id': p['carrier_id'], 'R': p['R'], 'L_remaining': p['L'],
                        'L_total': len(carrier['token_ids']), 'termination_reason': carrier['termination_reason'],
                        'Suppress_count': p['actions'].count('S'), 'actual_decisions': len(p['actions'])})
        for (node, h), v in sorted(memo.items()):
            values.append({'node_id': node, 'h': h, 'criterion': 'utility', 'V_R': v['V']['R'], 'V_L': v['V']['L'],
                'V_J': v['V']['J'], 'best_action': v['best_action'], 'selected_carrier_id': v['V']['carrier_id'],
                'actual_actions': v['V']['actions']})
            if h > 0: self.features[node]['available_remaining_depths'].append(h)
            for a, target in v['Q'].items():
                labels.append({'node_id': node, 'h': h, 'action': a, 'criterion': 'utility',
                    'Q_R': target['R'], 'Q_L': target['L'], 'Q_J': target['J'],
                    'selected_carrier_id': target['carrier_id'], 'actual_actions': target['actions']})
        for f in self.features.values(): f['available_remaining_depths'].sort()
        data = {'version': self.decoder.version, 'budget': self.decoder.budget, 'depth': self.depth,
            'trigger_ids': sorted(self.decoder.sr),
            'questions': [self.q], 'roots': roots, 'missing_root_bands': missing, 'states': self.states,
            'edges': list(self.edges.values()), 'carriers': self.carriers, 'features': list(self.features.values()),
            'q_labels': labels, 'v_labels': values, 'paths': paths, 'KV_files': []}
        # Keep unmarked legacy view.json files byte-for-byte resumable.
        if self.denominator != DEN:
            data['utility_length_denominator'] = self.denominator
        immutable_json(self.folder / 'view.json', data)
        summary = audit_question(self.project, self.folder, self.decoder.tok, self.decoder.grader,
                                 render=getattr(self.decoder, "render_carrier", None))
        immutable_json(self.folder / 'COMPLETE.json', {**summary, 'view_sha256': file_sha(self.folder / 'view.json')})
        self.decoder.bank.clear()
        return summary

def audit_question(project, folder, tokenizer, grader=grade_math500, *, render=None):
    from .tree_pilot_analysis import ViewTree
    project = Path(project); folder = Path(folder); data = read(folder / 'view.json'); tree = ViewTree(data)
    if data['KV_files'] or any(folder.rglob('*.pt')) or any(folder.rglob('cache.*')): raise ValueError('KV was written to disk')
    q = data['questions'][0]; traces = {}; total = 0
    for cid, c in tree.carriers.items():
        if c['cache_file'] is not None or len(c['token_ids']) > data['budget']: raise ValueError('Invalid cache/budget contract')
        path = project / c['directory']; receipt = read(path / 'receipt.json')
        if file_sha(path / 'outcome.json') != receipt['sha256']: raise ValueError('Carrier receipt changed')
        text = render(c) if render else tokenizer.decode(c['token_ids'], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        if text != (path / 'completion.txt').read_text() or grader(text, q['reference'], c['termination_reason']) != c['grade']:
            raise ValueError('Whole main trajectory decode/grading mismatch')
        trace = [json.loads(l) for l in (path / 'tokens.jsonl').read_text().splitlines()]
        if [r['offset'] for r in trace] != list(range(c['fork_step'], len(c['token_ids']))): raise ValueError('Main suffix trace offsets differ')
        if [r['committed_token_id'] for r in trace] != c['token_ids'][c['fork_step']:]: raise ValueError('Main suffix trace Tokens differ')
        forced = [r['offset'] for r in trace if r['requested_action'] == 'Suppress']
        expected = [c['fork_step']] if c['action'] == 'Suppress' else []
        if forced != expected: raise ValueError('A branch must intervene only once, then recover Vanilla')
        if c['new_tokens'] != len(trace): raise ValueError('New generation cost differs from saved trace')
        if c['parent_carrier_id']:
            parent = tree.carriers[c['parent_carrier_id']]
            if c['token_ids'][:c['fork_step']] != parent['token_ids'][:c['fork_step']]: raise ValueError('Branch prefix changed')
        total += c['new_tokens']; traces[cid] = trace
    for f in data['features']:
        n = tree.states[f['node_id']]; c = tree.carriers[n['carrier_id']]
        history = [e for e in c['events'] if e['step'] < n['step']]
        expected = precommit_features(n['step'], data['budget'], n['candidate_token_id'],
            ([e['step'] for e in history], [e['candidate_token_id'] for e in history]), False, f['logit_features'])
        if expected != f['features']: raise ValueError('Main causal feature history or budget is misaligned')
        compact=f.get('logit_storage')==COMPACT_LOGITS
        for name in (['hidden'] if compact else ['hidden','raw_logits']):
            b = f[name]
            if file_sha(project / b['file']) != b['sha256']: raise ValueError('Main scientific feature blob changed')
        if compact:
            expected_action=compact_action(f,set(data['trigger_ids']))
        else:
            import torch
            raw=np.fromfile(project / f['raw_logits']['file'],dtype='<f4')
            expected_action=argmax_action(torch.from_numpy(raw),set(data['trigger_ids']),'Suppress')
        if expected_action['candidate_token_id']!=n['candidate_token_id']: raise ValueError('Wrong original candidate')
        edge = tree.edges[n['node_id'], 'S']; suppressed = tree.carriers[edge['carrier_id']]
        token = suppressed['token_ids'][n['step']]
        if edge.get('fallback_reason') == 'EMPTY_NON_TRIGGER_LOGITS':
            if expected_action['fallback_reason'] != edge['fallback_reason'] or edge['carrier_id'] != tree.edges[n['node_id'],'A']['carrier_id']:
                raise ValueError('Invalid empty-support shared carrier')
            continue
        first = traces[suppressed['carrier_id']][0]
        if token != first['committed_token_id'] or first['candidate_token_id'] != n['candidate_token_id']:
            raise ValueError('Suppress does not start at the original uncommitted candidate')
        if token != expected_action['committed_token_id'] or first['effective_action'] != expected_action['effective_action']:
            raise ValueError('Suppress-Pre masked Top1 differs from saved raw Logits')
    tree.verify_targets()
    return {'status': 'NO_DISK_KV_FULL_QUESTION_AUDIT_PASSED', 'question_id': q['question_id'],
        'question_groups': 1, 'roots': len(tree.roots), 'controlled_states': len(tree.features),
        'state_h_pairs': len({(r['node_id'], r['h']) for r in data['q_labels']}), 'edges': len(tree.edges),
        'carriers': len(tree.carriers), 'scientific_new_tokens': total, 'KV_files': 0}

"""E5 generates only S from a sealed E1 prefix. Validate both frozen auxiliary panels."""
from collections import defaultdict
from itertools import permutations
from contextlib import ExitStack
import math
from pathlib import Path
import sys

from . import paper_latency as latency
from .paper_transition import boundary, termination
from .paper_cells import check_seal, pack_calls, restore_calls, run_stream
from .paper_review import PendingGrades
from .paper_repeats import REPEATS, seed_for_repeat
from .paper_store import (atomic, contract, csv_rows, digest, file_hash, json_rows,
                          once, put, put_rows, read, resolve_config)
from .profiles import PAPER_MODELS, paper_config

E5_MODELS = ('deepseek-r1-distill-qwen-7b', 'deepseek-r1-distill-llama-8b')
S_CONFIG = 'single_S'
PHASES = ('early', 'middle', 'late')
SELECTION = 'strict-thirds-permutation-v1'
SCORE_ATOL = 1e-5   # Independent CPU verification of each saved hidden state.


def verify_indices(evaluation, spec):
    """Check membership and order against the actual frozen E1 evaluation file."""
    p5, p6 = (spec['panels'][k] for k in ('e5_candidate_pool', 'e6_timing'))
    ids = defaultdict(list)
    for q in evaluation:
        ids[spec['dataset_aliases'][q['dataset']]].append(q['question_id'])
    ordered = sorted(ids['MATH500'], key=lambda q: digest([p5['selection_seed'], q]))
    if (len(set(ordered)) != p5['size'] or p5['target_per_model'] != p5['size'] or
            p5['dataset'] != 'MATH500' or tuple(p5['models']) != E5_MODELS or
            p5['score_bins'] != [0, .25, .5, .75, 1] or
            p5['selection'] != SELECTION or tuple(p5['phases']) != PHASES or
            p5['phase_denominator'] != 'thinking_content_tokens' or
            any(p5[k] is not True for k in ('require_all_phases', 'same_prefix_within_pair',
                'source_alternative_required', 'record_argmax_drift', 'bin_per_pair')) or
            p5['hidden_score_absolute_tolerance'] != SCORE_ATOL or
            csv_rows(p5['file']) != [dict(pool_order=str(i), question_id=q)
                                     for i, q in enumerate(ordered, 1)]):
        raise ValueError('E5 must use the prespecified permutation of the E1 MATH500 panel')
    latency.verify_index(ids, p6)


def has_conflict(root, paths, conflicts):
    for path in paths:
        rel = Path(path).relative_to(root)
        if any(rel == Path(c) or rel in Path(c).parents or Path(c) in rel.parents for c in conflicts):
            return True
    return False


def _sealed(root, folder, key, index, questions, refs, conflicts):
    """Require the exact model, frozen controller, panel, repeat, grade and host evidence."""
    from .paper_reports import _verify_shard_hosts
    loc = folder/'shards'/f's{index:04d}'
    if has_conflict(root, [folder, root/'release/lock.json'], conflicts):
        raise ValueError(f'Unresolved delivery conflict: {folder}')
    seal = check_seal(loc, key, questions=questions)
    _verify_shard_hosts(root, seal, conflicts)
    answers, grades = [json_rows(loc/name) for name in ('answers.jsonl', 'grades.jsonl')]
    ids = [q['question_id'] for q in questions]
    if seal['shard_id'] != index or [a['question_id'] for a in answers] != ids:
        raise ValueError('Wrong question slice in audit source')
    path = loc/'COMPLETE.json'
    refs[str(path.relative_to(root))] = file_hash(path)
    return loc, answers, grades


def _group_calls(loc, answers):
    calls = {a['question_id']: [] for a in answers}
    for c in json_rows(loc/'calls.jsonl'):
        if c['question_id'] not in calls:
            raise ValueError('Unknown question in two-phase call ledger')
        calls[c['question_id']].append(c)
    return calls


def _check_phases(a, calls, source, prefix):
    """Replay the charged thought and answer. A thinking EOS is legal only on the boundary."""
    restored = list(restore_calls(a, calls))
    if (len(restored) != 2 or [c['phase'] for c in restored] != ['thinking','answer'] or
            any(c['question_id'] != a['question_id'] or c['role'] != 'main' for c in restored)):
        raise ValueError('Expected a thinking call and one answer call')
    thought, answer = restored
    ids, final = thought['output_ids'], answer['output_ids']
    prompt, tail = a['prompt_ids'], answer['prompt_ids']
    n = len(prefix) + len(ids)
    eos, close = source['eos_ids'], source['close_think_id']
    ends = {*eos, close}
    if (not ids or any(t in ends for t in prefix+ids[:-1]) or any(t in eos for t in final[:-1]) or
            thought['prompt_ids'] != prompt+prefix or thought['limit'] != 9830-len(prefix) or
            tail[:len(prompt)] != prompt or tail[len(prompt):].count(close) != 1 or
            any(t in eos for t in tail[len(prompt):]) or answer['limit'] != 16384-n or
            ids+final != a['output_ids'] or a['G_main'] != len(ids)+len(final) or
            a['G_estimate'] or a['G_probe']):
        raise ValueError('Invalid main calls, original budget or shared answer prefix')
    cfg = dict(source=source, formal_main_budget=16384, think_ratio=.6)
    reason = boundary(cfg, ids[-1], n)
    if (a['termination'] != termination(cfg, final, 16384-n) or a['transition_reason'] != reason or
            a['forced_close'] != (reason == 'budget') or a['thinking_tokens'] != n or
            a['answer_limit'] != 16384-n or a['answer_tokens'] != len(final) or
            a['thinking_content_tokens'] != n-int(ids[-1] in ends)):
        raise ValueError('Inconsistent transition or answer termination')
    return ids


def _vanilla_records(loc, answers, grades, source):
    by_id = {a['question_id']: {} for a in answers}
    alternatives = {qid: {} for qid in by_id}
    for e in json_rows(loc/'events.jsonl'):
        if e['kind'] == 'sr18':
            positions = by_id[e['question_id']]
            if e['main_step'] in positions or e['actual_action'] != 'A' or e['requested_action'] != 'A':
                raise ValueError('Duplicate or intervened Vanilla event')
            measured, alt = e.get('alternative_measured'), e.get('alternative_id')
            if measured is True:
                if alt is not None and (type(alt) is not int or alt < 0 or alt in source['trigger_ids']):
                    raise ValueError('Invalid recorded Vanilla alternative')
                alternatives[e['question_id']][e['main_step']] = alt
            else:
                raise ValueError('Missing or inconsistent Vanilla alternative evidence')
            positions[e['main_step']] = e['candidate']
    calls = _group_calls(loc, answers)
    out = []
    triggers = set(source['trigger_ids'])
    for a, g in zip(answers, grades, strict=True):
        qid, tokens = a['question_id'], a['output_ids']
        if a['method'] != 'Vanilla':
            raise ValueError('Expected E1 Vanilla')
        thought = _check_phases(a, calls[qid], source, [])
        legal = {}
        for i, token in enumerate(thought):
            if token == source['close_think_id'] or token in source['eos_ids']:
                break
            if token in triggers:
                legal[i] = token
        if legal != by_id[qid]:
            raise ValueError('Vanilla event does not match the precommit trace')
        out.append(dict(question_id=qid, prompt=a['prompt_ids'], tokens=tokens,
                        thinking_content_tokens=a['thinking_content_tokens'],
                        events=legal, alternatives=alternatives[qid], correct=g['correct'], answer_sha256=g['answer_sha256']))
    return out


def phase_points(model, rows, seed):
    """One E1 round per third, with no replacement or out-of-phase fallback."""
    first = rows[0]
    if len(rows) != len(REPEATS) or any((r['question_id'], r['prompt']) !=
                                         (first['question_id'], first['prompt']) for r in rows):
        raise ValueError('E5 requires a matched prompt in all three rounds')
    qid = first['question_id']
    slots = []
    for row in rows:
        n = row['thinking_content_tokens']
        phases = {k: [] for k in PHASES}
        for at in row['events']:
            if not 0 <= at < n:
                raise ValueError('E5 trigger outside thinking content')
            if row['alternatives'].get(at) is not None:
                phases[PHASES[3 * at // n]].append(at)
        slots.append(phases)
    # Match rounds jointly. A greedy assignment could miss a feasible permutation.
    feasible = [order for order in permutations(PHASES)
                if all(slot[k] for slot, k in zip(slots, order, strict=True))]
    if not feasible:
        return [], {str(r): [k for k in PHASES if slot[k]]
                    for r, slot in zip(REPEATS, slots, strict=True)}
    order = min(feasible, key=lambda ks: digest([seed, model, qid, 'assignment', ks]))
    points = []
    for r, row, slot, phase in zip(REPEATS, rows, slots, order, strict=True):
        at = min(slot[phase], key=lambda i: (digest([seed, model, qid, r, phase, i]), i))
        prefix = row['tokens'][:at]
        candidate, alt = row['events'][at], row['alternatives'][at]
        points.append(dict(question_id=qid, repeat=r, phase=phase,
                           thinking_content_tokens=row['thinking_content_tokens'],
                           checkpoint_key=digest([model, qid, row['prompt'], prefix, candidate]),
                           prompt_ids=row['prompt'], prefix_ids=prefix, step=at,
                           candidate=candidate, source_alternative=alt,
                           allow=dict(repeat=r, answer_sha256=row['answer_sha256'],
                                      correct=row['correct'], tokens=len(row['tokens'])-at)))
    return points, None


def select_panel(root, model, campaign, release, questions, checkpoint_sha, conflicts):
    from .paper_campaign import blocks, ident, test_folder
    if model not in E5_MODELS:
        raise ValueError('Unsupported E5 model')
    settings = contract()['panels']['e5_candidate_pool']
    order = [q['question_id'] for q in csv_rows(settings['file'])]
    if set(order) != {q['question_id'] for q in questions} or len(order) != len(questions):
        raise ValueError('E5 requires the complete E1 MATH500 panel')
    row = resolve_config(model, 'vanilla')
    source = paper_config(dict(revision=PAPER_MODELS[model]['revision']), model)['source']
    refs, points, excluded = {}, {}, {}
    for index, group in blocks(questions):
        raw = []
        for rep in REPEATS:
            folder = test_folder(root, row, 'MATH500', rep)
            key = ident(release, campaign, row, 'E1', 'MATH500', rep, questions)
            records = _sealed(root, folder, key, index, group, refs, conflicts)
            raw.append(_vanilla_records(*records, source))
        for rows in zip(*raw, strict=True):
            qid = rows[0]['question_id']
            matches, missing = phase_points(model, rows, settings['checkpoint_seed'])
            if matches:
                points[qid] = matches
            else:
                excluded[qid] = missing
    selected = [p for q in order for p in points.get(q, ())]
    fields = ('question_id', 'repeat', 'phase', 'thinking_content_tokens',
              'checkpoint_key', 'step', 'candidate', 'source_alternative')
    manifest = dict(campaign=campaign, model_key=model, release_digest=release,
                    checkpoint_sha256=checkpoint_sha, source_sha256=refs, eligible=len(points),
                    selection=SELECTION, shortfall=settings['target_per_model']-len(points),
                    excluded_phases_by_repeat=excluded,
                    points=[{k: p[k] for k in fields} for p in selected])
    return manifest, selected


def _e5_key(manifest, repeat, questions):
    from .paper_campaign import ident
    key = ident(manifest['release_digest'], manifest['campaign'],
                dict(model_key=manifest['model_key'], config_id=S_CONFIG), 'E5', 'MATH500',
                repeat, questions, manifest['checkpoint_sha256'])
    return dict(key, selection_digest=digest(manifest))


def _e5_source(model):
    from .policy import FAMILIES
    cfg = paper_config(dict(revision=PAPER_MODELS[model]['revision']), model)
    return dict(cfg['source'], trigger_families={
        tok: FAMILIES.index(text.strip().lower()) for text, tok in cfg['sr18'].items()})


def _replay_score(actor, point, event, source):
    """Recover conditioning from the sealed Vanilla prefix and the unmasked replay logits."""
    if not getattr(actor, 'dynamic', False):
        return getattr(actor, 'predict', actor)(event['precommit_hidden'])
    import torch
    from .etcrc import features
    at = point['step']
    family = source['trigger_families'][point['candidate']]
    recent = sum(t in source['trigger_ids'] for t in point['prefix_ids'][-128:])
    if (event.get('decision_step'), event.get('family_id'), event.get('recent128')) != (at, family, recent):
        raise ValueError('E5 context differs from the Vanilla prefix')
    top, alt = torch.tensor([event['candidate_logit'], event['alternative_logit']], dtype=torch.float32)
    gap = top - alt
    # A historical candidate can rank below the recorded alternative on
    # re-prefill. Keep the signed diagnostic and use the trained feature transform.
    if not gap.isfinite() or event['logit_gap'] != gap.item():
        raise ValueError('Invalid E5 precommit logit gap')
    x = features(torch.tensor([at]), gap[None], torch.tensor([recent]), torch.eye(4)[[family]])
    hidden = torch.tensor([event['precommit_hidden']], dtype=torch.float32)
    p, raw, t, tau = actor.decision_tensor(hidden, context=x)[0].tolist()
    for name, value in [('raw_score', raw), ('threshold_logit', t), ('threshold', tau)]:
        if not math.isclose(event[name], value, rel_tol=0, abs_tol=SCORE_ATOL):
            raise ValueError(f'E5 {name} differs from the frozen controller')
    return p


def run_e5(root, model, campaign, release, tests, runtime, ck, checkpoint_sha, concurrency):
    """Replay only the suppressed suffix, under the same budget and grader as E1."""
    from .paper_campaign import blocks
    from .paper_grade import Grader
    from .paper_online import Online
    conflicts = [p for f in (root/'conflicts').glob('*.json') for p in read(f)['conflicts']]
    questions = [q for q in tests if q['dataset'] == 'math']
    manifest, points = select_panel(root, model, campaign, release, questions, checkpoint_sha, conflicts)
    base = root/'E5_score'/model
    if has_conflict(root, [base], conflicts):
        raise ValueError('Resolve E5 delivery conflicts before resuming')
    once(base/'panel'/'selected.json', manifest)
    by_id = {q['question_id']: q for q in questions}
    deferred = []
    if points:
        from .policy import Actor
        score = Actor(ck)
        source = _e5_source(model)

    def validate(q, answer):
        point = q['intervention']
        calls = [dict(c, question_id=q['question_id']) for c in pack_calls(answer)]
        verify_s(answer, point, calls, answer['events'], source, score)

    for repeat in REPEATS:
        selected = [dict(by_id[p['question_id']], intervention={k: v for k, v in p.items() if k != 'allow'})
                    for p in points if p['repeat'] == repeat]
        with ExitStack() as stack:
            engine = None
            grader = stack.enter_context(Grader())
            def generate(todo, observer):
                nonlocal engine
                if engine is None:
                    engine = stack.enter_context(Online(runtime, model, concurrency=concurrency,
                                                        seed=seed_for_repeat(repeat)))
                yield from engine.run('E5Suppress', todo, stage='E5', repeat=repeat,
                                      checkpoint=ck, call_observer=observer)
            key = _e5_key(manifest, repeat, selected)
            try:
                run_stream(base/S_CONFIG/f'r{repeat:02d}', key, blocks(selected), generate, grader,
                           validate_answer=validate,
                           execution=dict(host_digest=runtime['_host_digest'], command=sys.argv,
                                          concurrency=concurrency, gpu=runtime['gpu'], tp=1,
                                          seed=seed_for_repeat(repeat)))
            except PendingGrades as exc:
                deferred.append(str(exc))
                print(exc, file=sys.stderr, flush=True)
    if deferred:
        raise PendingGrades(f'{len(deferred)} E5 rounds pending. {deferred[0]}')
    return dict(eligible=manifest['eligible'], prefixes=len({p['checkpoint_key'] for p in points}),
                pairs=len(points), shortfall=manifest['shortfall'])


def verify_s(a, point, calls, events, source, score):
    """Tie the new suffix to the original prefix, token, score, budget and policy."""
    at = point['step']
    ids = a['output_ids']
    first = events[0] if events else {}
    thought = _check_phases(a, calls, source, point['prefix_ids'])
    if (a['method'] != 'E5Suppress' or a['checkpoint_key'] != point['checkpoint_key'] or
            a['question_id'] != point['question_id'] or len(point['prefix_ids']) != at or
            a['prefix_length'] != at or a['prompt_ids'] != point['prompt_ids'] or not 0 <= at < 9830):
        raise ValueError('S branch violates the source prefix or original budget')
    if (first.get('kind') != 'sr18' or first['step'] != 0 or first['actual_action'] != 'S' or
            first['requested_action'] != 'S' or first['committed_id'] != ids[0] or
            first['candidate'] != point['candidate'] or a['candidate'] != point['candidate'] or
            first['alternative_id'] != ids[0] or a['alternative_id'] != ids[0] or
            ids[0] in source['trigger_ids'] or any(e.get('actual_action') == 'S' for e in events[1:])):
        raise ValueError('E5 requires one substitution at the selected trigger')
    if a['repeat'] != point['repeat']:
        raise ValueError('E5 source round mismatch')
    for field in ('replay_candidate', 'replay_alternative'):
        if type(first.get(field)) is not int or first[field] < 0:
            raise ValueError('Missing E5 prefill ranking evidence')
    if first['replay_alternative'] in source['trigger_ids']:
        raise ValueError('Invalid E5 prefill alternative')
    if ids[0] != point['source_alternative']:
        raise ValueError(f"E5 alternative differs from original E1 logits for {point['question_id']}")
    prob = a['p_S']
    if (not 0 <= prob <= 1 or first['p_S'] != prob or
            not math.isclose(_replay_score(score, point, first, source), prob, rel_tol=0, abs_tol=SCORE_ATOL)):
        raise ValueError('Suppression score does not match the frozen controller')
    close = source['close_think_id']
    eos = source['eos_ids']
    continuation = []
    for pos, tok in enumerate(thought):
        if tok == close or tok in eos:
            break
        if pos and tok in source['trigger_ids']:
            continuation.append(pos)
    if continuation != [e['step'] for e in events[1:] if e['kind'] == 'sr18']:
        raise ValueError('Incomplete event ledger after the S action')
    for e in events[1:]:
        step = e['step']
        if not 0 < step < len(thought) or e['committed_id'] != ids[step]:
            raise ValueError('Unaligned S continuation event')
        if (e['kind'] != 'sr18' or e['actual_action'] != 'A' or
              e['requested_action'] != 'A' or e['candidate'] != ids[step]):
            raise ValueError('S branch did not return to Vanilla')
    return prob


def audit_e5(root, model, campaign, release, questions, checkpoint, conflicts, refs):
    from .paper_campaign import blocks
    from .policy import Actor
    path, sha = checkpoint
    base = root/'E5_score'/model
    manifest, points = select_panel(root, model, campaign, release, questions, sha, conflicts)
    selected = base/'panel'/'selected.json'
    if has_conflict(root, [base], conflicts) or read(selected) != manifest:
        raise ValueError('E5 selection or E1 source changed')
    refs.update(manifest['source_sha256'])
    refs[str(selected.relative_to(root))] = file_hash(selected)
    if not points:
        return dict(model=model, eligible=0, shortfall=manifest['shortfall'],
                    prefixes=0, pairs=0, reason='no complete three-phase assignment', bins=[]), []
    source = _e5_source(model)
    score = Actor(path)
    pairs = []
    for repeat in REPEATS:
        current = [p for p in points if p['repeat'] == repeat]
        folder = base/S_CONFIG/f'r{repeat:02d}'
        by_id = {q['question_id']: q for q in questions}
        selected_questions = [by_id[p['question_id']] for p in current]
        key = _e5_key(manifest, repeat, selected_questions)
        for i, group in blocks(current):
            loc, answers, grades = _sealed(root, folder, key, i,
                                           [by_id[p['question_id']] for p in group], refs, conflicts)
            events = defaultdict(list)
            for e in json_rows(loc/'events.jsonl'):
                events[e['question_id']].append(e)
            calls = _group_calls(loc, answers)
            for p, a, grade in zip(group, answers, grades, strict=True):
                prob = verify_s(a, p, calls[p['question_id']], events[p['question_id']], source, score)
                event = events[p['question_id']][0]
                allow = p['allow']
                pairs.append(dict(model=model, question_id=p['question_id'], step=p['step'],
                                  phase=p['phase'], thinking_content_tokens=p['thinking_content_tokens'],
                                  checkpoint_key=p['checkpoint_key'], repeat=repeat, p_S=prob,
                                  candidate=p['candidate'], alternative_id=a['alternative_id'],
                                  source_alternative=p['source_alternative'],
                                  replay_candidate=event['replay_candidate'],
                                  replay_alternative=event['replay_alternative'],
                                  candidate_drift=event['replay_candidate'] != p['candidate'],
                                  alternative_drift=event['replay_alternative'] != p['source_alternative'],
                                  A_sha256=allow['answer_sha256'], S_sha256=grade['answer_sha256'],
                                  A_tokens=allow['tokens'], S_tokens=len(a['output_ids']),
                                  A_correct=allow['correct'], S_correct=grade['correct']))
    return dict(model=model, eligible=manifest['eligible'], shortfall=manifest['shortfall'],
                **summarize_e5(points, pairs)), pairs


def build_audit_reports(root, *, campaign, lock, checkpoints, evaluation_rows, conflicts, valid=None):
    """Build E5 independently of the separate, potentially still running E6 job."""
    aliases = contract()['dataset_aliases']
    math_rows = [q for q in evaluation_rows if aliases[q['dataset']] == 'MATH500']
    out = root/'reports'/'E5'
    out.mkdir(parents=True, exist_ok=True)
    refs, complete, missing, paired = {}, [], [], []
    for model in E5_MODELS:
        plot = out/(model+'.svg')
        try:
            if model not in checkpoints:
                raise ValueError('missing verified main controller')
            summary, rows = audit_e5(root, model, campaign, lock, math_rows,
                                     checkpoints[model], conflicts, refs)
            complete.append(summary)
            paired.extend(rows)
            if summary['prefixes']:
                atomic(plot, _score_svg(model, summary).encode())
            else:
                plot.unlink(missing_ok=True)
        except (ValueError, KeyError, IndexError, TypeError, OSError, RuntimeError) as exc:
            missing.append(dict(model=model, reason=str(exc)))
            plot.unlink(missing_ok=True)
    put_rows(out/'refs.jsonl', [dict(path=p, sha256=h) for p, h in refs.items()])
    put_rows(out/'pairs.jsonl', paired)
    put(out/'summary.json', dict(campaign=campaign, release_digest=lock, complete=complete, missing=missing))
    return {'E5': dict(complete=len(complete), missing=len(missing), path=str(out))}


def summarize_e5(points, pairs):
    """Each retained question contributes one observation from each phase and repeat."""
    def key(p):
        return p['question_id'], p['repeat'], p['phase'], p['checkpoint_key']
    expected = {key(p) for p in points}
    if (len(expected) != len(points) or len(pairs) != len(expected) or
            {key(p) for p in pairs} != expected or any(not 0 <= p['p_S'] <= 1 for p in pairs)):
        raise ValueError('Incomplete or invalid E5 observations')
    by_question = defaultdict(list)
    for p in pairs:
        by_question[p['question_id']].append(p)
    for rows in by_question.values():
        if (sorted(r['repeat'] for r in rows) != list(REPEATS) or
                sorted(r['phase'] for r in rows) != sorted(PHASES)):
            raise ValueError('E5 requires one round per phase')
    return dict(**_summary(pairs), by_phase={phase: _summary([p for p in pairs if p['phase']==phase])
                                            for phase in PHASES})


def _summary(pairs):
    bins = []
    for i in range(4):
        group = [p for p in pairs if (i == 0 or p['p_S'] > i/4) and p['p_S'] <= (i+1)/4]
        members = {p['checkpoint_key'] for p in group}
        n = len(group)
        a = sum(p['A_correct'] and not p['S_correct'] for p in group)
        s = sum(p['S_correct'] and not p['A_correct'] for p in group)
        diff = [p['A_tokens']-p['S_tokens'] for p in group if p['A_correct'] and p['S_correct']]
        bins.append(dict(lower=i/4, upper=(i+1)/4, lower_inclusive=i == 0,
                         prefixes=len(members), pairs=n, only_A=a, only_S=s, both_correct=len(diff),
                         only_A_rate=a/n if n else None, only_S_rate=s/n if n else None,
                         delta_accuracy_pp=100*(s-a)/n if n else None,
                         both_correct_mean_tokens_saved=sum(diff)/len(diff) if diff else None))
    return dict(prefixes=len({p['checkpoint_key'] for p in pairs}), pairs=len(pairs), bins=bins,
                candidate_drift=sum(p['candidate_drift'] for p in pairs),
                alternative_drift=sum(p['alternative_drift'] for p in pairs),
                any_drift=sum(p['candidate_drift'] or p['alternative_drift'] for p in pairs))


def _score_svg(model,summary):
    """One panel for flips, one for conditional savings. Missing means have no bar."""
    import html
    bins=summary['bins']
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="720" height="490" viewBox="0 0 720 490">',
           '<rect width="720" height="490" fill="white"/><g font-family="sans-serif" fill="#172033">',
           f'<text x="22" y="26" font-size="18">{html.escape(model)} · E5 single intervention</text>',
           '<text x="22" y="54">Fraction of complete pairs</text>',
           '<text x="185" y="77" fill="#276281">Only A correct</text><text x="361" y="77" fill="#bf682f">Only S correct</text>']
    for y,v in [(92,'1.0'),(147,'0.5'),(202,'0.0')]:
        parts+= [f'<path d="M70 {y}H680" stroke="#dde3e8"/><text x="28" y="{y+4}">{v}</text>']
    parts+=['<text x="22" y="264">Mean tokens saved by S when both arms are correct</text>']
    vals=[b['both_correct_mean_tokens_saved'] for b in bins]
    cap=max([abs(v) for v in vals if v is not None]+[1.])
    for y,v in [(295,cap),(350,0),(405,-cap)]:
        parts+=[f'<path d="M70 {y}H680" stroke="#dde3e8"/><text x="4" y="{y+4}" font-size="12">{v:.4g}</text>']
    for i,b in enumerate(bins):
        x=104+i*152
        for j,(k,color) in enumerate([('only_A_rate','#276281'),('only_S_rate','#bf682f')]):
            v=b[k]
            if v is not None:
                parts+=[f'<rect x="{x+j*33}" y="{202-v*110}" width="29" height="{v*110}" fill="{color}"/>']
        v=vals[i]
        if v is not None:
            h=abs(v)*55/cap
            parts+=[f'<rect x="{x+10}" y="{350-h if v>0 else 350}" width="42" height="{h}" fill="#337b57"/>']
        else: parts+=[f'<text x="{x}" y="343">NA</text>']
        label=('[0,.25]','(.25,.50]','(.50,.75]','(.75,1]')[i]
        parts+=[f'<text x="{x}" y="435">{label}</text><text x="{x}" y="456" font-size="12">{b["prefixes"]} prefixes</text>']
    return ''.join(parts+['<text x="276" y="482">Frozen suppression score</text></g></svg>'])

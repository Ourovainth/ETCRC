"""E5 generates only S from a sealed E1 prefix. E6 only reads measured E1 rows."""
from collections import defaultdict
from contextlib import ExitStack
import math
from pathlib import Path
import sys

from . import paper_latency as latency
from .paper_cells import check_seal, pack_calls, restore_calls, run_shard
from .paper_review import PendingGrades
from .paper_repeats import REPEATS, seed_for_repeat
from .paper_store import (atomic, contract, csv_rows, digest, file_hash, json_rows,
                          once, put, put_rows, read, resolve_config)
from .profiles import PAPER_MODELS, paper_config

E5_MODELS = ('qwen3-8b', 'deepseek-r1-distill-llama-8b')
S_CONFIG = 'single_S'
REPLAY_ATOL = 1e-4  # Only for repeated forward passes in the same right-closed bin.
SCORE_ATOL = 1e-5   # Independent CPU verification of each saved hidden state.


def verify_indices(evaluation, spec):
    """Check membership and order against the actual frozen E1 evaluation file."""
    p5, p6 = (spec['panels'][k] for k in ('e5_candidate_pool', 'e6_timing'))
    ids = defaultdict(list)
    for q in evaluation:
        ids[spec['dataset_aliases'][q['dataset']]].append(q['question_id'])
    ordered = sorted(ids['MATH500'], key=lambda q: digest([p5['selection_seed'], q]))
    if (len(set(ordered)) != p5['size'] or tuple(p5['models']) != E5_MODELS or
            p5['score_bins'] != [0, .25, .5, .75, 1] or
            p5['source_alternative_if_measured'] is not True or p5['replay_same_bin'] is not True or
            p5['replay_score_absolute_tolerance'] != REPLAY_ATOL or
            p5['hidden_score_absolute_tolerance'] != SCORE_ATOL or
            csv_rows(p5['file']) != [dict(pool_order=str(i), question_id=q)
                                     for i, q in enumerate(ordered, 1)]):
        raise ValueError('E5 must use the prespecified permutation of the E1 MATH500 panel')
    timed = [dict(dataset=ds, question_id=q) for ds in latency.DATASETS for q in ids[ds]]
    if (p6['model'] != latency.MODEL or tuple(p6['methods']) != latency.METHODS or
            tuple(p6['datasets']) != latency.DATASETS or p6['concurrency'] != 1 or
            p6['timing_protocol'] != latency.PROTOCOL or p6['first_request_cached_tokens'] != 0 or
            p6['questions'] != len(timed) or csv_rows(p6['file']) != timed):
        raise ValueError('E6 index differs from the complete E1 MATH500 and AMC23 panels')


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


def _vanilla_records(loc, answers, grades, source, model):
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
            elif measured is not False or alt is not None or model != latency.MODEL:
                raise ValueError('Missing or inconsistent Vanilla alternative evidence')
            positions[e['main_step']] = e['candidate']
    calls = json_rows(loc/'calls.jsonl')
    out = []
    triggers = set(source['trigger_ids'])
    for a, g, c in zip(answers, grades, calls, strict=True):
        qid, tokens = a['question_id'], a['output_ids']
        c, = restore_calls(a, [c])
        if (a['method'] != 'Vanilla' or c['question_id'] != qid or c['role'] != 'main' or
                c['prompt_ids'] != a['prompt_ids'] or c['limit'] != 16384 or
                tokens != c['output_ids'] or len(tokens) != a['G_main'] or
                a['G_probe'] or a['G_estimate'] or not tokens or len(tokens) > 16384):
            raise ValueError('Expected an uninterrupted E1 Vanilla generation')
        eos, close = source['eos_ids'], source['close_think_id']
        if (any(t in eos for t in tokens[:-1]) or
                (tokens[-1] not in eos and len(tokens) != 16384) or
                (len(tokens) > 9830 and close not in tokens[:9831] and tokens[9830] not in eos)):
            raise ValueError('Bad Vanilla termination or thinking boundary')
        legal = {}
        for i, token in enumerate(tokens[:9830]):
            if token == source['close_think_id'] or token in source['eos_ids']:
                break
            if token in triggers:
                legal[i] = token
        if legal != by_id[qid]:
            raise ValueError('Vanilla event does not match the precommit trace')
        out.append(dict(question_id=qid, prompt=a['prompt_ids'], tokens=tokens,
                        events=legal, alternatives=alternatives[qid], correct=g['correct'], answer_sha256=g['answer_sha256']))
    return out


def common_point(model, rows, seed):
    """Choose by seed alone, without using grades, lengths after the event or scores."""
    first = rows[0]
    if len(rows) != len(REPEATS) or any((r['question_id'], r['prompt']) !=
                                         (first['question_id'], first['prompt']) for r in rows):
        raise ValueError('E5 requires a matched prompt in all three rounds')
    qid = first['question_id']
    candidates = []
    for at, tok in first['events'].items():
        if any(r['events'].get(at) != tok or r['tokens'][:at] != first['tokens'][:at] for r in rows[1:]):
            continue
        # Timed Vanilla does not compute S. Else require the same legal alternative
        # in all source rounds before applying the prespecified, outcome-blind draw.
        measured = [r['alternatives'][at] for r in rows if at in r.get('alternatives', {})]
        if measured and (len(measured) != len(rows) or None in measured or len(set(measured)) != 1):
            continue
        candidates.append(at)
    if not candidates:
        return None
    at = min(candidates, key=lambda i: (digest([seed, model, qid, i]), i))
    prefix = first['tokens'][:at]
    token = first['tokens'][at]
    return dict(question_id=qid, checkpoint_key=digest([model, qid, first['prompt'], prefix, token]),
                prompt_ids=first['prompt'], prefix_ids=prefix, step=at, candidate=token,
                source_alternative=first.get('alternatives', {}).get(at),
                allow=[dict(repeat=r, answer_sha256=row['answer_sha256'], correct=row['correct'],
                            tokens=len(row['tokens'])-at) for r, row in zip(REPEATS, rows, strict=True)])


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
    refs, points = {}, {}
    for index, group in blocks(questions):
        raw = []
        for rep in REPEATS:
            folder = test_folder(root, row, 'MATH500', rep)
            key = ident(release, campaign, row, 'E1', 'MATH500', rep, questions)
            records = _sealed(root, folder, key, index, group, refs, conflicts)
            raw.append(_vanilla_records(*records, source, model))
        for rows in zip(*raw, strict=True):
            p = common_point(model, rows, settings['checkpoint_seed'])
            if p:
                points[p['question_id']] = p
    selected = [points[q] for q in order if q in points][:settings['target_per_model']]
    # Keep only references in the manifest. Prefixes and A are reconstructed from E1.
    manifest = dict(campaign=campaign, model_key=model, release_digest=release,
                    checkpoint_sha256=checkpoint_sha, source_sha256=refs, eligible=len(points),
                    shortfall=settings['target_per_model']-len(selected),
                    points=[{k: p[k] for k in ('question_id', 'checkpoint_key', 'step', 'candidate', 'source_alternative')}
                            for p in selected])
    return manifest, selected


def _e5_key(manifest, repeat, questions):
    from .paper_campaign import ident
    key = ident(manifest['release_digest'], manifest['campaign'],
                dict(model_key=manifest['model_key'], config_id=S_CONFIG), 'E5', 'MATH500',
                repeat, questions, manifest['checkpoint_sha256'])
    return dict(key, selection_digest=digest(manifest))


def _check_replay(anchors, point, answer, prob):
    key = point['checkpoint_key']
    alt = answer['alternative_id']
    first_alt, first_score = anchors.setdefault(key, (alt, prob))
    same_bin = all((prob <= b) == (first_score <= b) for b in (.25, .5, .75))
    if (alt != first_alt or not same_bin
            or not math.isclose(prob, first_score, rel_tol=0, abs_tol=REPLAY_ATOL)):
        raise ValueError(f"E5 replay drift for {point['question_id']} r{answer['repeat']}: "
                         f"alternative {alt} vs {first_alt}, score {prob} vs {first_score}. "
                         "Resume with --batch-size 1 to retry uncommitted answers.")
    return first_score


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
    selected = [dict(by_id[p['question_id']], intervention={k: v for k, v in p.items() if k != 'allow'})
                for p in points]
    anchors, deferred = {}, []
    if selected:
        from .policy import Actor
        score = Actor(ck).predict
        source = paper_config(dict(revision=PAPER_MODELS[model]['revision']), model)['source']

    def validate(q, answer):
        point = q['intervention']
        call, = pack_calls(answer)
        call['question_id'] = q['question_id']
        prob = verify_s(answer, point, call, answer['events'], source, score)
        _check_replay(anchors, point, answer, prob)

    for repeat in REPEATS:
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
            for i, group in blocks(selected):
                folder = base/S_CONFIG/f'r{repeat:02d}'/'shards'/f's{i:04d}'
                try:
                    run_shard(folder, key, i, group, generate, grader, validate_answer=validate,
                              execution=dict(host_digest=runtime['_host_digest'], command=sys.argv,
                                             concurrency=concurrency, gpu=runtime['gpu'], tp=1,
                                             seed=seed_for_repeat(repeat)))
                except PendingGrades as exc:
                    deferred.append(str(exc))
                    print(exc, file=sys.stderr, flush=True)
    if deferred:
        raise PendingGrades(f'{len(deferred)} E5 shards pending. {deferred[0]}')
    return dict(prefixes=len(selected), pairs=len(selected)*len(REPEATS), shortfall=manifest['shortfall'])


def verify_s(a, point, call, events, source, score):
    """Tie the new suffix to the original prefix, token, score, budget and policy."""
    at = point['step']
    ids = a['output_ids']
    first = events[0] if events else {}
    decoded, = restore_calls(a, [call])
    if (a['method'] != 'E5Suppress' or a['checkpoint_key'] != point['checkpoint_key'] or
            a['question_id'] != point['question_id'] or call['question_id'] != a['question_id'] or
            a['prefix_length'] != at or a['prompt_ids'] != point['prompt_ids'] or
            decoded['prompt_ids'] != point['prompt_ids'] + point['prefix_ids'] or
            decoded['limit'] != 16384-at or decoded['role'] != 'main' or decoded['output_ids'] != ids or
            not ids or len(ids) != a['G_main'] or a['G_probe'] or a['G_estimate'] or
            at+len(ids) > 16384 or not 0 <= at < 9830):
        raise ValueError('S branch violates the source prefix or original budget')
    if (first.get('kind') != 'sr18' or first['step'] != 0 or first['actual_action'] != 'S' or
            first['requested_action'] != 'S' or first['committed_id'] != ids[0] or
            first['candidate'] != point['candidate'] or a['candidate'] != point['candidate'] or
            first['alternative_id'] != ids[0] or a['alternative_id'] != ids[0] or
            ids[0] in source['trigger_ids'] or any(e.get('actual_action') == 'S' for e in events[1:])):
        raise ValueError('E5 requires one substitution at the selected trigger')
    if point.get('source_alternative') is not None and ids[0] != point['source_alternative']:
        raise ValueError(f"E5 alternative differs from original E1 logits for {point['question_id']}")
    prob = a['p_S']
    if (not 0 <= prob <= 1 or first['p_S'] != prob or
            not math.isclose(score(first['precommit_hidden']), prob, rel_tol=0, abs_tol=SCORE_ATOL)):
        raise ValueError('Suppression score does not match the frozen controller')
    close = source['close_think_id']
    eos = source['eos_ids']
    if (ids[-1] not in eos and at+len(ids) != 16384 or
            a['termination'] != ('EOS' if ids[-1] in eos else 'MAX_NEW_TOKENS') or
            any(t in eos for t in ids[:-1])):
        raise ValueError('S branch terminated incorrectly')
    boundary = 9830-at
    if len(ids)>boundary and close not in ids[:boundary+1] and ids[boundary] not in eos:
        raise ValueError('S branch exceeded the shared thinking budget')
    continuation = []
    for pos, tok in enumerate(ids):
        if tok == close or tok in eos:
            break
        if pos and tok in source['trigger_ids']:
            continuation.append(pos)
    if continuation != [e['step'] for e in events[1:] if e['kind'] == 'sr18']:
        raise ValueError('Incomplete event ledger after the S action')
    for e in events[1:]:
        step = e['step']
        if not 0 < step < len(ids) or e['committed_id'] != ids[step]:
            raise ValueError('Unaligned S continuation event')
        if e['kind'] == 'forced_close':
            if step != boundary or ids[step] != close:
                raise ValueError('Incorrect S thinking boundary')
        elif (e['kind'] != 'sr18' or e['actual_action'] != 'A' or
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
                    prefixes=0, pairs=0, reason='no shared trigger', bins=[]), []
    source = paper_config(dict(revision=PAPER_MODELS[model]['revision']), model)['source']
    score = Actor(path).predict
    pairs, anchors = [], {}
    for repeat in REPEATS:
        folder = base/S_CONFIG/f'r{repeat:02d}'
        by_id = {q['question_id']: q for q in questions}
        selected_questions = [by_id[p['question_id']] for p in points]
        key = _e5_key(manifest, repeat, selected_questions)
        for i, group in blocks(points):
            loc, answers, grades = _sealed(root, folder, key, i,
                                           [by_id[p['question_id']] for p in group], refs, conflicts)
            events = defaultdict(list)
            for e in json_rows(loc/'events.jsonl'):
                events[e['question_id']].append(e)
            calls = json_rows(loc/'calls.jsonl')
            for p, a, grade, call in zip(group, answers, grades, calls, strict=True):
                prob = verify_s(a, p, call, events[p['question_id']], source, score)
                p['p_S'] = _check_replay(anchors, p, a, prob)
                allow = p['allow'][REPEATS.index(repeat)]
                pairs.append(dict(model=model, question_id=p['question_id'], step=p['step'],
                                  checkpoint_key=p['checkpoint_key'], repeat=repeat, p_S=p['p_S'],
                                  replay_p_S=prob, alternative_id=a['alternative_id'],
                                  source_alternative=p['source_alternative'],
                                  A_sha256=allow['answer_sha256'], S_sha256=grade['answer_sha256'],
                                  A_tokens=allow['tokens'], S_tokens=len(a['output_ids']),
                                  A_correct=allow['correct'], S_correct=grade['correct']))
    return dict(model=model, eligible=manifest['eligible'], shortfall=manifest['shortfall'],
                **summarize_e5(points, pairs)), pairs


def audit_e6(root, campaign, release, panel, checkpoint, conflicts, refs):
    from .paper_campaign import blocks, ident, test_folder
    records = []
    for method in latency.METHODS:
        row = resolve_config(latency.MODEL, method)
        sha = checkpoint[1] if method == 'ETCRC' else None
        for ds in latency.DATASETS:
            qs = panel[ds]
            for rep in REPEATS:
                key = ident(release, campaign, row, 'E1', ds, rep, qs, sha)
                folder = test_folder(root, row, ds, rep)
                for index, group in blocks(qs):
                    loc, answers, _ = _sealed(root, folder, key, index, group, refs, conflicts)
                    if any(a['method'] != method for a in answers):
                        raise ValueError('Wrong timed method')
                    records.extend(latency.latency_records(root, loc, answers, method, ds, rep, release))
    ids = {ds: [q['question_id'] for q in panel[ds]] for ds in latency.DATASETS}
    means, paired = latency.aggregate(records, ids)
    return means, paired, records


def build_audit_reports(root, *, campaign, lock, checkpoints, evaluation_rows, conflicts, valid=None):
    """Only complete, matched cells can produce publication values. Invalidate stale reports."""
    aliases = contract()['dataset_aliases']
    panel = defaultdict(list)
    for q in evaluation_rows:
        panel[aliases[q['dataset']]].append(q)
    reports = {}
    for kind, models in [('E5', E5_MODELS), ('E6', (latency.MODEL,))]:
        out = root/'reports'/kind
        out.mkdir(parents=True, exist_ok=True)
        refs, complete, missing, paired, measurements = {}, [], [], [], []
        for model in models:
            try:
                if model not in checkpoints:
                    raise ValueError('missing verified main controller')
                if kind == 'E5':
                    summary, rows = audit_e5(root, model, campaign, lock, panel['MATH500'],
                                             checkpoints[model], conflicts, refs)
                    complete.append(summary)
                    paired.extend(rows)
                    if summary['prefixes']:
                        atomic(out/(model+'.svg'), _score_svg(model, summary).encode())
                    else:
                        (out/(model+'.svg')).unlink(missing_ok=True)
                else:
                    complete, paired, measurements = audit_e6(root, campaign, lock, panel, checkpoints[model],
                                                              conflicts, refs)
            except (ValueError, KeyError, IndexError, TypeError, OSError, RuntimeError) as exc:
                missing.append(dict(model=model, reason=str(exc)))
                if kind == 'E5':
                    (out/(model+'.svg')).unlink(missing_ok=True)
        put_rows(out/'refs.jsonl', [dict(path=p, sha256=h) for p, h in refs.items()])
        if kind == 'E6':
            put_rows(out/'requests.jsonl', measurements)
            put_rows(out/'paired_speedups.jsonl', paired)
            put(out/'means.json', complete)
        else:
            put_rows(out/'pairs.jsonl', paired)
        put(out/'summary.json', dict(campaign=campaign, release_digest=lock, complete=complete, missing=missing))
        reports[kind] = dict(complete=len(complete), missing=len(missing), path=str(out))
    return reports


def summarize_e5(points, pairs):
    """Keep the prefix count separate from the three matched outcomes per prefix."""
    scores = {p['checkpoint_key']: p['p_S'] for p in points}
    if len(scores) != len(points) or any(not 0 <= p <= 1 for p in scores.values()):
        raise ValueError('Duplicate prefix or invalid score')
    expected = {(key, r) for key in scores for r in REPEATS}
    actual = {(p['checkpoint_key'], p['repeat']) for p in pairs}
    if actual != expected or len(pairs) != len(expected):
        raise ValueError(f'E5 requires {len(REPEATS)} matched pairs per frozen prefix')
    bins = []
    for i in range(4):
        members = {k for k, s in scores.items() if (i == 0 or s > i/4) and s <= (i+1)/4}
        group = [p for p in pairs if p['checkpoint_key'] in members]
        n = len(group)
        a = sum(p['A_correct'] and not p['S_correct'] for p in group)
        s = sum(p['S_correct'] and not p['A_correct'] for p in group)
        diff = [p['A_tokens']-p['S_tokens'] for p in group if p['A_correct'] and p['S_correct']]
        bins.append(dict(lower=i/4, upper=(i+1)/4, lower_inclusive=i == 0,
                         prefixes=len(members), pairs=n, only_A=a, only_S=s, both_correct=len(diff),
                         only_A_rate=a/n if n else None, only_S_rate=s/n if n else None,
                         delta_accuracy_pp=100*(s-a)/n if n else None,
                         both_correct_mean_tokens_saved=sum(diff)/len(diff) if diff else None))
    return dict(prefixes=len(points), pairs=len(pairs), bins=bins)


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

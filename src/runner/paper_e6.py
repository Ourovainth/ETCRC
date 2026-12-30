"""Run or verify the independent, single-device latency study without reading E1 test rows."""
from contextlib import ExitStack
from pathlib import Path
import sys

from . import paper_latency as timing
from .paper_audits import _sealed, has_conflict
from .paper_campaign import blocks, controller, ident
from .paper_cells import run_shard
from .paper_fidelity_receipt import ensure_fidelity
from .paper_grade import Grader
from .paper_online import Online
from .paper_repeats import seed_for_repeat
from .paper_reports import verified_controller
from .paper_review import PendingGrades
from .paper_store import check_host, file_hash, lock, put, put_rows, read, resolve_config


def panel(evaluation):
    by_id = {q['question_id']: q for q in evaluation}
    return {ds: [by_id[qid] for qid in ids] for ds, ids in timing.panel_ids().items()}


def _inputs(root, campaign, release, valid):
    conflicts = [p for f in (root/'conflicts').glob('*.json') for p in read(f)['conflicts']]
    if has_conflict(root, [timing.base(root)], conflicts):
        raise ValueError('Resolve conflicting E6 deliveries before continuing')
    row = resolve_config(timing.MODEL, 'tree')
    fit = controller(root, row)/'fit'
    if not (fit/'selected.json').is_file():
        raise ValueError(f'E6 needs the frozen {timing.MODEL} full_hidden K3 controller. Complete selection first.')
    winner, _, _ = verified_controller(root, row, release, campaign, valid, {}, conflicts)
    return (fit/winner['file'], winner['sha256']), conflicts


def _cells(root, campaign, release, questions, checkpoint, repeat):
    for method in timing.METHODS:
        row = resolve_config(timing.MODEL, method)
        ck, checksum = checkpoint if method == 'ETCRC' else (None, None)
        for ds in timing.DATASETS:
            qs = questions[ds]
            key = ident(release, campaign, row, 'E6', ds, repeat, qs, checksum)
            key['timing_protocol'] = timing.PROTOCOL
            yield method, ck, ds, qs, key, timing.cell(root, row, ds, repeat)


def measure(root, campaign, release, questions, checkpoint, rt):
    """Run the E1 seed schedule serially on one device with one frozen controller."""
    host = rt['_host_digest']
    uuid = timing.gpu_uuid(check_host(root, host, release, timing.MODEL)['environment'])
    device = timing.base(root)/'device.json'
    if device.exists() and read(device) != dict(protocol=timing.PROTOCOL, host_digest=host, gpu_uuid=uuid):
        raise ValueError('Resume E6 on its original host and physical GPU')
    deferred = []
    for repeat in timing.REPEATS:
        deferred.extend(_measure_round(root, campaign, release, questions, checkpoint, rt, repeat, uuid))
    if deferred:
        raise PendingGrades(f'{len(deferred)} E6 shards pending. {deferred[0]}')


def _measure_round(root, campaign, release, questions, checkpoint, rt, repeat, uuid):
    """Only load an engine when this round has missing answers. Warm each method separately."""
    host = rt['_host_digest']
    seed = seed_for_repeat(repeat)
    execution = dict(host_digest=host, command=list(sys.argv), concurrency=1, gpu=rt['gpu'],
                     seed=seed, chunked_prefill=True, prefix_caching=True, tp=1)
    deferred = []
    with Grader() as grader, ExitStack() as stack:
        engine = None
        prepared = {}
        for method, ck, ds, qs, key, cell in _cells(root, campaign, release, questions, checkpoint, repeat):
            if method == 'Vanilla' and ds == timing.DATASETS[0]:
                ensure_fidelity(root, rt, timing.MODEL, method, release)

            def generate(todo, observer):
                nonlocal engine
                if engine is None:
                    timing.check_available(uuid)
                    engine = stack.enter_context(Online(rt, timing.MODEL, concurrency=1, seed=seed))
                if method not in prepared:
                    timing.check_exclusive(uuid)
                    prepared[method] = timing.prepare(engine, method, repeat, ck, root, host, release)
                yield from timing.timed_answers(engine, method, todo, repeat, ck,
                                                prepared[method], observer)

            for index, group in blocks(qs):
                folder = cell/'shards'/f's{index:04d}'
                try:
                    run_shard(folder, key, index, group, generate, grader, execution=execution)
                except PendingGrades as exc:
                    deferred.append(str(exc))
                    print(exc, file=sys.stderr, flush=True)
                else:
                    print(f'E6 r{repeat:02d} {method} {ds} s{index:04d} sealed', flush=True)
    return deferred


def audit(root, campaign, release, questions, checkpoint, conflicts, refs):
    device_file = timing.base(root)/'device.json'
    device = read(device_file)
    refs[str(device_file.relative_to(root))] = file_hash(device_file)
    cells = [cell for repeat in timing.REPEATS
             for cell in _cells(root, campaign, release, questions, checkpoint, repeat)]
    expected = {cell/'shards'/f's{i:04d}'/'COMPLETE.json'
                for _, _, _, qs, _, cell in cells for i, _ in blocks(qs)}
    extras = set(timing.base(root).glob('**/shards/*/COMPLETE.json')) - expected
    if extras:
        raise ValueError(f'Unexpected E6 shard: {min(extras)}')
    records = []
    for method, _, ds, qs, key, cell in cells:
        for index, group in blocks(qs):
            loc, answers, _ = _sealed(root, cell, key, index, group, refs, conflicts)
            records.extend(timing.latency_records(root, loc, answers, method, ds, key['repeat'], release))
    ids = {ds: [q['question_id'] for q in questions[ds]] for ds in timing.DATASETS}
    means, paired = timing.aggregate(records, ids)
    if device != dict(protocol=timing.PROTOCOL, host_digest=records[0]['host'], gpu_uuid=records[0]['gpu_uuid']):
        raise ValueError('E6 timing device differs from the frozen device')
    return means, paired, records


def report(root, campaign, release, valid, questions):
    """Invalidate incomplete or conflicted standalone results, preserving legacy E1 reports."""
    out = root/'reports/E6/standalone'
    refs, missing = {}, []
    try:
        checkpoint, conflicts = _inputs(root, campaign, release, valid)
        for path in (checkpoint[0], checkpoint[0].parent/'selected.json'):
            refs[str(path.relative_to(root))] = file_hash(path)
        means, paired, records = audit(root, campaign, release, questions, checkpoint, conflicts, refs)
    except (ValueError, KeyError, IndexError, TypeError, OSError, RuntimeError) as exc:
        missing.append(dict(model=timing.MODEL, reason=str(exc)))
        means, paired, records = [], [], []
    put_rows(out/'refs.jsonl', [dict(path=p, sha256=h) for p, h in refs.items()])
    put_rows(out/'requests.jsonl', records)
    put_rows(out/'paired_speedups.jsonl', paired)
    put(out/'means.json', means)
    put(out/'summary.json', dict(campaign=campaign, release_digest=release, protocol=timing.PROTOCOL,
                                  selection_seed=timing.SELECTION_SEED, repeat_ids=timing.REPEATS,
                                  engine_seeds=timing.SEEDS,
                                  complete=means, missing=missing))
    return dict(complete=len(means), requests=len(records), missing=missing, path=str(out))


def run(root, campaign, release, valid, evaluation, rt=None):
    from .paper_transfer import _recover
    questions = panel(evaluation)
    # Never hold the ordinary report/import lock while generating timing requests.
    with lock(Path(root)/'E6_timing/.run.lock', blocking=False):
        if rt is not None:
            with lock(Path(root)/'.import.lock'):
                _recover(root)
                checkpoint, _ = _inputs(root, campaign, release, valid)
            measure(root, campaign, release, questions, checkpoint, rt)
        with lock(Path(root)/'.import.lock'):
            _recover(root)
            status = report(root, campaign, release, valid, questions)
        if status['missing']:
            raise ValueError(f"Incomplete standalone E6. {status['missing'][0]['reason']} "
                             f"See {status['path']}/summary.json. Use e6 --gpu ID to run or resume.")
        return status

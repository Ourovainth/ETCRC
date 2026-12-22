"""Independent E6 latency on a frozen, paired, single-round panel."""
from collections import defaultdict
import json
import math
import os
from pathlib import Path
from random import Random
from statistics import fmean
import subprocess
import time

from .paper_store import check_host, contract, csv_rows, json_rows, once

PROTOCOL = 'E6-serial-v1'
REPEAT = 1
SELECTION_SEED = 2026103005
COUNTS = {'MATH500': 100, 'AMC23': 40}
MODEL = 'qwen3-8b'
METHODS = ('Vanilla', 'CGRS', 'ETCRC')
DATASETS = ('MATH500', 'AMC23')
WARMUP = dict(question_id='synthetic-warmup', dataset='math',
              question='Calculate the sum of the integers from 1 through 12.', reference='78')


def verify_index(ids, spec):
    """Replay the published draw without touching training or model RNG state."""
    chosen = {'MATH500': Random(SELECTION_SEED).sample(ids['MATH500'], COUNTS['MATH500']),
              'AMC23': ids['AMC23']}
    rows = [dict(dataset=d, question_id=q) for d in DATASETS for q in chosen[d]]
    if (spec['model'] != MODEL or tuple(spec['methods']) != METHODS or
            tuple(spec['datasets']) != DATASETS or spec['concurrency'] != 1 or
            spec['timing_protocol'] != PROTOCOL or spec['first_request_cached_tokens'] != 0 or
            spec['source'] != 'standalone' or spec['repeats'] != 1 or spec['repeat_id'] != REPEAT or
            spec['selection_seed'] != SELECTION_SEED or len(ids['MATH500']) != 500 or
            (spec['math_sample_size'], spec['amc_sample_size']) != tuple(COUNTS.values()) or
            spec['questions'] != len(rows) or len({r['question_id'] for r in rows}) != sum(COUNTS.values()) or
            csv_rows(spec['file']) != rows):
        raise ValueError('E6 must use the frozen 100 MATH500 and 40 AMC23 questions in order')


def panel_ids():
    rows = csv_rows(contract()['panels']['e6_timing']['file'])
    return {d: [r['question_id'] for r in rows if r['dataset'] == d] for d in DATASETS}


def base(root):
    return Path(root)/'E6_timing'/MODEL


def cell(root, row, dataset):
    return base(root)/row['config_id']/dataset/f'r{REPEAT:02d}'


def gpu_uuid(environment):
    # paper_campaign.environment() records UUID, name, driver and memory in this order.
    gpu = environment['gpu'].split(',', 1)[0].strip()
    if not gpu.startswith('GPU-'):
        raise ValueError('E6 needs the physical GPU UUID')
    return gpu


def _ours(pid):
    seen = set()
    while pid > 1 and pid not in seen:
        if pid == os.getpid():
            return True
        seen.add(pid)
        try:
            pid = int(Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            return False
    return False


def _compute_pids(uuid):
    proc = subprocess.run(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                           '--format=csv,noheader,nounits'], check=True,
                          capture_output=True, text=True, timeout=15)
    pids = [int(pid) for device, pid in (line.split(',', 1) for line in proc.stdout.splitlines() if line)
            if device.strip() == uuid]
    return pids


def check_available(uuid):
    # Refuse before allocating model memory on a GPU running any other job.
    if any(not _ours(pid) for pid in _compute_pids(uuid)):
        raise RuntimeError('E6 GPU is busy. Leave existing jobs running and retry on an idle device.')


def check_exclusive(uuid):
    pids = _compute_pids(uuid)
    if not pids or not all(map(_ours, pids)):
        raise RuntimeError('E6 timing needs an exclusive GPU. Resume the same job on the assigned device.')
    return sorted(pids)


def prepare(engine, method, repeat, checkpoint, root, host, release):
    if repeat != REPEAT: raise ValueError('E6 uses one round only')
    env = check_host(root, host, release, MODEL)['environment']
    uuid = gpu_uuid(env)
    once(base(root)/'device.json', dict(protocol=PROTOCOL, host_digest=host, gpu_uuid=uuid))
    ready = engine.prepare_timing(method, checkpoint)
    warm, = engine.run(method, [WARMUP], stage='warmup', repeat=repeat,
                       checkpoint=checkpoint, concurrency=1)
    if warm['question_id'] != WARMUP['question_id']:
        raise RuntimeError('Timing warm-up did not complete')
    return dict(protocol=PROTOCOL, gpu_uuid=uuid, host_digest=host,
                prepared=ready, warmup=warm['question_id'], engine_instance=warm['engine_instance'])


def first_request_cache(call):
    """vLLM 0.10.2 returns None on reset. Only a cold first request provides evidence."""
    cached = call.get('num_cached_tokens')
    if type(cached) is not int or cached != 0 or call.get('role') != 'main':
        raise ValueError(f'E6 needs a cold first main request, got num_cached_tokens={cached!r}')
    return cached


def timed_answers(engine, method, questions, repeat, checkpoint, receipt, observer):
    """Finish one question before starting the next. Disk syncs stay outside the clock."""
    for q in questions:
        if engine.reset_prefix_cache() is False:
            raise RuntimeError('Could not reset the prefix cache before a timed question')
        before = check_exclusive(receipt['gpu_uuid'])
        log = []
        try:
            start = time.time_ns()
            row, = engine.run(method, [dict(q, measure_latency=True)], stage='E6', repeat=repeat,
                              checkpoint=checkpoint, concurrency=1,
                              call_observer=lambda *args: log.append(args))
            end = time.time_ns()
            after = check_exclusive(receipt['gpu_uuid'])
        finally:
            # Keep each call in the operational ledger, including on ordinary exceptions.
            for args in log:
                observer(*args)
        if row['max_active'] != 1 or row['engine_instance'] != receipt['engine_instance']:
            raise ValueError('Latency row was not generated by the warmed serial engine')
        # Subsequent requests within this question may legitimately reuse the prefix.
        if not row.get('calls'):
            raise ValueError('Missing first call for E6')
        cached = first_request_cache(row['calls'][0])
        row['timing'] = dict(receipt, reset_requested=True, first_cached_tokens=cached,
                             before_pids=before, after_pids=after,
                             utc_start_ns=start, utc_end_ns=end)
        yield row


def latency_records(root, folder, answers, method, dataset, repeat, release):
    """Validate raw request clocks, including the serial auxiliary calls, on sealed E6 data."""
    executions = {r['attempt_id']: r['execution'] for r in json_rows(folder/'executions.jsonl')}
    windows = defaultdict(list)
    with (folder/'calls.jsonl').open() as stream:
        for line in stream:
            call = json.loads(line)
            sequence = windows[call['question_id']]
            if call['ledger_call_index'] != len(sequence):
                raise ValueError('E6 call order changed')
            if not sequence:
                first_request_cache(call)
            sequence.append((call['started_ns'], call['finished_ns']))
    hosts = {}
    for a in answers:
        qid = a['question_id']
        execution = executions[a['execution_attempt_id']]
        h = execution['host_digest']
        if h not in hosts:
            hosts[h] = gpu_uuid(check_host(root, h, release, MODEL)['environment'])
        t = a.get('timing', {})
        if (repeat != REPEAT or a.get('stage') != 'E6' or a['method'] != method or
                execution['concurrency'] != 1 or a['max_active'] != 1 or
                t.get('protocol') != PROTOCOL or t.get('host_digest') != h or
                t.get('gpu_uuid') != hosts[h] or t.get('reset_requested') is not True or
                type(t.get('first_cached_tokens')) is not int or t['first_cached_tokens'] != 0 or
                t.get('engine_instance') != a['engine_instance'] or
                t.get('warmup') != WARMUP['question_id'] or
                t.get('prepared', {}).get('method') != method or
                (method == 'ETCRC' and not t['prepared'].get('actor_preloaded')) or
                (method == 'CGRS' and not t['prepared'].get('author_precompiled')) or
                not t.get('before_pids') or not t.get('after_pids')):
            raise ValueError(f'Missing or incompatible serial timing evidence for {qid}')
        begin, end = a['started_ns'], a['finished_ns']
        cursor = begin
        for left, right in windows[qid]:
            if not cursor <= left < right <= end:
                raise ValueError('Unordered or unaccounted inference call')
            cursor = right
        if (not windows[qid] or len(windows[qid]) != a['prefill_requests']
                or not math.isclose(a['seconds'], (end-begin)/1e9, rel_tol=1e-9)
                or not 0 < t['utc_start_ns'] < t['utc_end_ns']):
            raise ValueError(f'Invalid request interval for {qid}')
        yield dict(protocol=PROTOCOL, dataset=dataset, question_id=qid, method=method, repeat=repeat,
                   first_cached_tokens=t['first_cached_tokens'], tokens=a['total_tokens'], seconds=(end-begin)/1e9, host=h, gpu_uuid=hosts[h],
                   start=t['utc_start_ns'], end=t['utc_end_ns'])


def aggregate(records, panel):
    """Pair the single measurement per method on each identical question."""
    devices = {(r['host'], r['gpu_uuid']) for r in records}
    if len(devices) != 1:
        raise ValueError('E6 needs a single host and GPU across all methods')
    rows = {}
    last = 0
    for r in sorted(records, key=lambda r: r['start']):
        if r['start'] < last or r['end'] <= r['start']:
            raise ValueError('Overlapping or invalid E6 timing windows')
        last = r['end']
        key = (r['dataset'], r['question_id'], r['method'], r['repeat'])
        if (r.get('protocol') != PROTOCOL or key in rows
                or type(r.get('first_cached_tokens')) is not int or r['first_cached_tokens'] != 0
                or type(r['tokens']) is not int or r['tokens'] <= 0
                or r['seconds'] <= 0 or not math.isfinite(r['seconds'])):
            raise ValueError('Invalid or duplicated timed answer')
        rows[key] = r
    expected = {(ds, q, method, REPEAT) for ds in DATASETS for q in panel[ds] for method in METHODS}
    if (any(not panel[ds] or len(set(panel[ds])) != len(panel[ds]) for ds in DATASETS)
            or set(rows) != expected):
        raise ValueError('Incomplete E6 timing panel or unmatched question IDs')
    means, paired = [], []
    for ds in DATASETS:
        by_method = {}
        for method in METHODS:
            per_question = {}
            for q in panel[ds]:
                answer = rows[ds, q, method, REPEAT]
                per_question[q] = {k: answer[k] for k in ('tokens', 'seconds')}
            by_method[method] = per_question
            avg = {k: fmean(x[k] for x in per_question.values()) for k in ('tokens', 'seconds')}
            if method == 'Vanilla':
                baseline = avg['seconds']
            means.append(dict(dataset=ds, method=method, questions=len(per_question),
                              rounds=1, mean_seconds=avg['seconds'], mean_tokens=avg['tokens'],
                              latency_reduction_pct=100*(1-avg['seconds']/baseline)))
        if ds == 'MATH500':
            for q in panel[ds]:
                v = by_method['Vanilla'][q]
                for method in METHODS[1:]:
                    cur = by_method[method][q]
                    paired.append(dict(question_id=q, method=method, vanilla=v, measured=cur,
                                       token_speedup=v['tokens']/cur['tokens'],
                                       time_speedup=v['seconds']/cur['seconds']))
    return means, paired

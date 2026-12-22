"""Recoverable batched validation/test cells; publication requires every expected grade."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from itertools import chain
from uuid import uuid4
from .paper_attempt import Attempt
from .paper_fidelity_receipt import BASELINES,live_fidelity,shard_method,verify_fidelity
import time
import hashlib
import json
from collections import Counter
import shutil
from functools import lru_cache
from .paper_grade import GRADER_VERSION
from .paper_review import PendingGrades, adjudicate, verify_review
from .paper_store import contract,digest,file_hash,json_rows,lock,once,put,put_rows,read

FILES=('expected_keys.jsonl','answers.jsonl','calls.jsonl','events.jsonl','grades.jsonl','errors.jsonl','executions.jsonl')


def total(answer):
    costs=[answer[k] for k in ('G_main','G_probe','G_estimate')]
    if any(type(c)!=int or c<0 for c in costs):raise ValueError('Invalid token ledger')
    return sum(costs)


def pack_calls(answer):
    """Losslessly encode repeated prompt IDs within one question. Generation counts stay explicit."""
    initial=answer.get('prompt_ids',[])
    previous=initial
    for c in answer['calls']:
        out={k:v for k,v in c.items() if k not in ('prompt_ids','ids','output_ids','events')}
        if 'output_ids' in c and c['output_ids']!=c['ids']:raise ValueError('Mismatched output ID alias')
        out['output_ids']=c['ids']
        if 'prompt_ids' in c:
            ids=c['prompt_ids']
            matches=[]
            for label,base in [('answer_prompt',initial),('prior_call_input_and_output',previous)]:
                n=next((i for i,(a,b) in enumerate(zip(ids,base)) if a!=b),min(len(ids),len(base)))
                matches.append((n,label))
            n,label=max(matches,key=lambda item:item[0])
            out['prompt_replay']=dict(base=label,prefix_length=n,suffix=ids[n:],sha256=digest(ids))
            previous=ids+c['ids']
        yield out


def restore_calls(answer,encoded):
    """Yield exact prompt/output IDs in call order for a single question."""
    initial=answer.get('prompt_ids',[]);previous=initial
    for c in encoded:
        data=dict(c)
        if 'prompt_replay' in data:
            ref=data.pop('prompt_replay')
            base={'answer_prompt':initial,'prior_call_input_and_output':previous}[ref['base']]
            n=ref['prefix_length']
            if not 0<=n<=len(base):raise ValueError('Invalid prompt replay offset')
            ids=base[:n]+ref['suffix']
            if digest(ids)!=ref['sha256']:raise ValueError('Replayed input does not match original prompt')
            data['prompt_ids']=ids;previous=ids+c['output_ids']
        data['ids']=c['output_ids']
        yield data


def question_digest(q):
    # Exclude E5 intervention metadata. Bind the actual frozen problem and reference.
    return digest({k:q[k] for k in ('question_id','dataset','question','reference') if k in q})


@lru_cache(maxsize=1)
def _datasets():
    return {**{v:k for k,v in contract()['dataset_aliases'].items()}, 'MATH_validation':'math'}


def _route(identity, answer, q=None):
    if identity.get('profile') != 'eval_ratio06_b16384':
        return
    method = shard_method(identity)
    if identity.get('stage') == 'E5' and identity['config_id'] == 'single_S':
        method = 'E5Suppress'
    dataset = _datasets().get(identity['dataset'])
    if ((method is not None and answer.get('method') != method)
            or (dataset is not None and answer.get('dataset') != dataset)
            or answer.get('stage') != identity['stage'] or answer.get('repeat') != identity['repeat']
            or (q is not None and ('dataset' in q and q['dataset'] != answer.get('dataset')
                                   or q['question_id'] != answer['question_id']))):
        raise ValueError(f"Wrong method, dataset, stage, repeat or question for {answer['question_id']}")


def check_seal(folder,identity=None,*,questions=None):
    p=Path(folder)
    receipt=read(p/'COMPLETE.json')
    if receipt.get('schema')!='paper-shard-v2' or (identity is not None and receipt['identity']!=identity):
        raise ValueError('Shard identity mismatch: '+str(folder))
    if set(receipt['file_sha256'])!=set(FILES) or any(file_hash(p/n)!=receipt['file_sha256'][n] for n in FILES):
        raise ValueError('Shard checksum mismatch: '+str(folder))
    exp=json_rows(p/FILES[0]);answers=json_rows(p/'answers.jsonl');grades=json_rows(p/'grades.jsonl')
    ids=[r['question_id'] for r in exp]
    if (len(ids)!=receipt['count'] or len(set(ids))!=len(ids) or
        any([r['question_id'] for r in rows]!=ids for rows in (answers,grades)) or
        any(any(k.get(x)!=y for x,y in receipt['identity'].items()) for k in exp)):
        raise ValueError('Shard question keys do not match')
    if any(g.get('correct') not in (0,1) or g.get('total_tokens')!=total(a) or
           g.get('answer_sha256')!=digest(a) or g.get('grader_release')!=receipt['identity']['release_digest']
           for a,g in zip(answers,grades)):raise ValueError('Unresolved or misaligned grade')
    key=receipt['identity']
    if questions is not None and [q['question_id'] for q in questions] != ids:
        raise ValueError('Wrong frozen question slice')
    for i,(a,g) in enumerate(zip(answers,grades,strict=True)):
        q=questions[i] if questions is not None else None
        _route(key,a,q)
        if (g.get('repeat') != key['repeat'] or a.get('total_tokens') != total(a)
                or g.get('grader_version') != GRADER_VERSION
                or g.get('status') not in ('graded','reviewed')
                or (q is not None and g.get('grader_question_sha256') != question_digest(q))):
            raise ValueError('Wrong grade version, question, reference, repeat or token cost')
        if q is not None:
            verify_review(key['release_digest'],q,a,g)
    ops=json_rows(p/'executions.jsonl')
    runs={x['attempt_id']:x for x in ops}
    if (not ops or len(ops)!=len(runs) or sum(x['status']=='complete' for x in ops)!=1
            or sorted({x['execution']['host_digest'] for x in ops if 'host_digest' in x['execution']})!=receipt.get('host_digests')
            or any(a.get('execution_attempt_id') not in runs for a in answers)):
        raise ValueError('Invalid per-shard execution provenance')
    tally={qid:Counter() for qid in ids}
    observed=set()
    with (p/'calls.jsonl').open() as stream:
        for line in stream:
            item=json.loads(line);qid=item['question_id'];idx=item['ledger_call_index'];role=item['role']
            if qid not in tally or role not in ('main','probe','estimate') or (qid,idx) in observed:
                raise ValueError('Invalid call in sealed ledger')
            observed.add((qid,idx))
            tally[qid][role]+=len(item['output_ids'])
    if any(any(tally[a['question_id']][k]!=a['G_'+k] for k in ('main','probe','estimate')) for a in answers):
        raise ValueError('Sealed call ledger differs from attributed Token costs')
    for a in answers:
        executed=runs[a['execution_attempt_id']]['execution']
        if 'host_digest' in executed and not a.get('engine_instance'):
            raise ValueError('Missing engine prefill provenance')
    engines=sorted({(runs[a['execution_attempt_id']]['execution']['host_digest'],a['engine_instance'])
                    for a in answers if a.get('engine_instance') and 'host_digest' in runs[a['execution_attempt_id']]['execution']})
    if [list(e) for e in engines]!=receipt.get('engines'):
        raise ValueError('Sealed prefill identity differs')
    if receipt['identity'].get('profile')=='eval_ratio06_b16384' and (
            not engines or any(not r['execution'].get('host_digest') for r in ops)):
        raise ValueError('Formal shard requires execution, host and prefill receipts')
    engine_hashes={}
    if receipt['host_digests']:
        from .paper_store import check_host,safe_id
        from .paper_prefill_receipt import verify_receipt
        root=next((x for x in p.parents if (x/'release/hosts').is_dir()),None)
        if root is None:raise ValueError('Missing referenced host evidence')
        hosts={h:check_host(root,h,receipt['identity']['release_digest'],receipt['identity']['model_key'])
               for h in receipt['host_digests']}
        for h,instance in engines:
            path=root/'release'/'hosts'/h/'prefill'/(safe_id(instance)+'.json')
            engine_hashes[str(path.relative_to(root))]=file_hash(path)
            evidence=read(path)
            loads={runs[a['execution_attempt_id']]['execution']['concurrency'] for a in answers
                   if a['engine_instance']==instance and runs[a['execution_attempt_id']]['execution']['host_digest']==h}
            for concurrency in loads:
                verify_receipt(evidence,model=receipt['identity']['model_key'],host=h,instance=instance,kind='online',
                               concurrency=concurrency,host_revision=hosts[h]['revision'])
    if engine_hashes!=receipt.get('engine_file_sha256'):
        raise ValueError('Changed sealed prefill evidence')
    method=shard_method(receipt['identity'])
    if method in BASELINES or receipt.get('fidelity_file_sha256'):
        root=next((x for x in p.parents if (x/'release').is_dir()),None)
        if root is None:raise ValueError('Missing campaign fidelity evidence')
        verify_fidelity(root,receipt['identity']['model_key'],method,receipt['identity']['release_digest'],[h for h,_ in engines],receipt)
    return receipt


class _Shard:
    """One durable shard. Active requests can belong to several such shards at once."""

    def __init__(self, folder, ident, index, questions, execution, validate):
        self.folder = Path(folder)
        self.root = next((x for x in self.folder.parents if (x/'release').is_dir()), None)
        self.ident, self.index, self.questions = ident, index, questions
        self.execution, self.validate = execution, validate
        self.by_id = {q['question_id']: q for q in questions}
        if not questions or len(self.by_id) != len(questions):
            raise ValueError('Expected unique question IDs')
        self.expected = [dict(ident, question_id=q) for q in self.by_id]
        self.method = shard_method(ident)
        self.guard = ExitStack()
        self.attempt = None

    def cached(self, qid, name):
        return self.folder/'progress'/digest(qid)/(name+'.json')

    def open(self):
        """Never wait for another producer while holding live GPU requests."""
        folder, ident = self.folder, self.ident
        try:
            self.guard.enter_context(lock(folder/'.work.lock', blocking=False))
        except BlockingIOError as exc:
            raise RuntimeError(f'Shard in use, leave its worker running and resume later: {folder}') from exc
        if (folder/'COMPLETE.json').exists():
            seal = check_seal(folder, ident, questions=self.questions)
            if seal['shard_id'] != self.index or json_rows(folder/'expected_keys.jsonl') != self.expected:
                raise ValueError('Changed assignment')
            if self.validate is not None:
                from collections import defaultdict
                calls, events = defaultdict(list), defaultdict(list)
                for c in json_rows(folder/'calls.jsonl'): calls[c['question_id']].append(c)
                for e in json_rows(folder/'events.jsonl'): events[e['question_id']].append(e)
                for a in json_rows(folder/'answers.jsonl'):
                    qid = a['question_id']
                    self.validate(self.by_id[qid], dict(a, calls=list(restore_calls(a, calls[qid])), events=events[qid]))
            return seal
        if self.method in BASELINES:
            if self.root is None: raise ValueError('Missing campaign fidelity evidence')
            live_fidelity(self.root, ident['model_key'], self.method, ident['release_digest'],
                          [(self.execution or {}).get('host_digest')])
        once(folder/'assignment.json', dict(identity=ident, questions=[question_digest(q) for q in self.questions]))
        self.todo = []
        for qid, q in self.by_id.items():
            path = self.cached(qid, 'answer')
            if not path.exists():
                self.todo.append(q)
            elif self.validate is not None:
                # E5 anchors and its scoring model stay on the dispatch thread.
                a = read(path)
                _route(ident, a, q)
                self.validate(q, a)
        self.pending = {q['question_id'] for q in self.todo}
        # Recovery after a hard stop between recording timing and publishing the seal.
        for old in (folder/'attempt_runs').glob('*/end.json'):
            prev = read(old)
            if prev['status'] == 'complete': put(old, dict(prev, status='completed_before_seal'))
        self.attempt = Attempt(folder, self.execution)
        return None

    def save(self, answer):
        qid = answer['question_id']
        if qid not in self.pending: raise ValueError('Unexpected or repeated generator output')
        total(answer)
        _route(self.ident, answer, self.by_id[qid])
        if not answer.get('calls') or 'events' not in answer or 'visible' not in answer:
            raise ValueError('Missing generation ledger')
        for role, field in (('main','G_main'), ('probe','G_probe'), ('estimate','G_estimate')):
            if sum(len(c['ids']) for c in answer['calls'] if c['role']==role) != answer[field]:
                raise ValueError(f'Call ledger differs for {role}')
        if any(c['role'] not in ('main','probe','estimate') for c in answer['calls']):
            raise ValueError('Unknown call role')
        if self.execution is None:
            for i, c in enumerate(answer['calls']):
                rid = digest([qid, i])
                self.attempt.call('start', qid, rid, c['role'])
                self.attempt.call('end', qid, rid, c['role'], len(c['ids']))
        if self.validate is not None: self.validate(self.by_id[qid], answer)
        put(self.cached(qid, 'answer'), dict(answer, execution_attempt_id=self.attempt.where.name))
        self.attempt.event('answer', qid)
        self.pending.remove(qid)

    def fail(self, exc):
        try:
            if self.attempt is not None:
                self.attempt.finish('failed')
                put(self.folder/'attempts'/f'{time.time_ns()}.json', dict(error=type(exc).__name__, detail=str(exc)))
        finally:
            self.guard.close()

    def seal(self, grade):
        if self.pending: raise RuntimeError('Backend returned incomplete work')
        folder, root, ident, questions = self.folder, self.root, self.ident, self.questions
        expected, cached, attempt = self.expected, self.cached, self.attempt
        method, shard_index, fidelity = self.method, self.index, {}
        answers=[];calls=[];events=[];grades=[]
        for q in questions:
            qid=q['question_id'];raw=cached(qid,'answer').read_bytes()
            cached_hash=hashlib.sha256(raw).hexdigest()
            a=json.loads(raw);del raw
            gp=cached(qid,'grade')
            g=read(gp) if gp.exists() else None
            if a.get('question_id')!=qid:raise ValueError('Cached answer question mismatch')
            _route(ident,a,q)
            ai={k:v for k,v in a.items() if k not in ('calls','events')}
            answers.append(dict(ai,total_tokens=total(a)))
            binding=dict(question_id=qid,cached_answer_sha256=cached_hash,answer_sha256=digest(answers[-1]),grader_release=ident['release_digest'],
                         grader_question_sha256=question_digest(q),grader_version=GRADER_VERSION)
            if (not isinstance(g,dict) or g.get('correct') not in (0,1)
                    or any(g.get(k)!=v for k,v in binding.items())):
                g=adjudicate(root,ident['release_digest'],q,a,grade(q,a))
                if g.get('question_id')!=qid:raise ValueError('Grader question mismatch')
                g=dict(g,**binding)
                g.setdefault('status','graded' if g.get('correct') in (0,1) else 'grader_error')
                put(gp,g)
            if g['correct'] in (0,1):verify_review(ident['release_digest'],q,a,g)
            for i,c in enumerate(pack_calls(a)):
                calls.append(dict(c,question_id=qid,ledger_call_index=i))
            for i,e in enumerate(a['events']):events.append(dict(e,question_id=qid,event_index=i))
            grades.append(dict(g,total_tokens=total(a),repeat=ident['repeat']))
        log=folder/'attempts'
        errors=[read(p) for p in sorted(log.glob('*.json'))]+[g for g in grades if g['correct'] is None]
        for filename,rows in zip(FILES[:6],(expected,answers,calls,events,grades,errors),strict=True):put_rows(folder/filename,rows)
        if any(g['correct'] not in (0,1) for g in grades):
            raise PendingGrades(f'Pending grade in {folder}. Generation preserved. Inspect errors.jsonl and paper.py review.')
        attempt.finish('complete'); executions=list(Attempt.rows(folder))
        put_rows(folder/'executions.jsonl',executions)
        run_by_id={e['attempt_id']:e['execution'] for e in executions}
        engines=sorted({(run_by_id[a['execution_attempt_id']]['host_digest'],a['engine_instance'])
                        for a in answers if a.get('engine_instance') and 'host_digest' in run_by_id[a['execution_attempt_id']]})
        engine_hashes={}
        if engines:
            from .paper_store import safe_id
            root=next(x for x in folder.parents if (x/'release/hosts').is_dir())
            for h,instance in engines:
                rel=f'release/hosts/{safe_id(h)}/prefill/{safe_id(instance)}.json'
                engine_hashes[rel]=file_hash(root/rel)
        if method in BASELINES:
            fidelity=live_fidelity(root,ident['model_key'],method,ident['release_digest'],[h for h,_ in engines])
        seal=dict(fidelity_file_sha256=fidelity,engine_file_sha256=engine_hashes,engines=engines,host_digests=sorted({e['execution']['host_digest'] for e in executions if 'host_digest' in e['execution']}),schema='paper-shard-v2',shard_id=shard_index,identity=ident,count=len(expected),
                  file_sha256={n:file_hash(folder/n) for n in FILES})
        put(folder/'COMPLETE.json',seal)
        try:check_seal(folder,ident,questions=questions)
        except BaseException:
            (folder/'COMPLETE.json').unlink()
            raise
        # Only compact the working copies from this shard, after the permanent ledgers validate.
        shutil.rmtree(folder/'progress',ignore_errors=True)
        return seal

def run_shard(folder, ident, shard_index, questions, generate, grade, *, execution=None, validate_answer=None):
    """Single-shard entry point, also used for isolated serial timing."""
    shard = _Shard(folder, ident, shard_index, questions, execution, validate_answer)
    try:
        existing = shard.open()
        if existing is not None: return existing
        if shard.todo:
            rows = generate(shard.todo, shard.attempt.call) if execution is not None else generate(shard.todo)
            for answer in rows: shard.save(answer)
        return shard.seal(grade)
    except BaseException as exc:
        shard.fail(exc)
        raise
    finally:
        shard.guard.close()


def run_stream(cell, ident, groups, generate, grade, *, execution, validate_answer=None, on_seal=None):
    """Feed one dataset/round/controller to one continuous decode queue.

    A question keeps its original assignment, attempt log and lock. A single CPU
    worker owns the grader. Once a shard drains it can seal in the background,
    even when an earlier shard still has a long request in flight.
    """
    # This is operational metadata only. The scientific identity and question
    # digests stay unchanged across old and new runs.
    if execution is not None:
        execution = dict(execution, stream_id=uuid4().hex)
    groups = list(groups)
    ids = [q['question_id'] for _, qs in groups for q in qs]
    if len(set(ids)) != len(ids) or len({i for i, _ in groups}) != len(groups):
        raise ValueError('Duplicate question or shard in stream')
    # Detect an older worker even if it is already several shards ahead.
    # Reacquire the real per-shard lease on admission to close the race.
    for index, _ in groups:
        path = cell/'shards'/f's{index:04d}'/'.work.lock'
        if path.exists():
            try:
                with lock(path, blocking=False):
                    pass
            except BlockingIOError as exc:
                raise RuntimeError(f'Shard in use, leave its worker running and resume later: {path.parent}') from exc
    active, owners, futures, deferred = set(), {}, [], []

    def finished(shard):
        if on_seal is not None: on_seal(shard.index)

    def finalize(shard):
        try:
            shard.seal(grade)
        except BaseException as exc:
            shard.fail(exc)
            raise
        finally:
            shard.guard.close()
        finished(shard)

    def enqueue(shard):
        futures.append(worker.submit(finalize, shard))
        active.remove(shard)

    def questions():
        for index, group in groups:
            shard = _Shard(cell/'shards'/f's{index:04d}', ident, index, group, execution, validate_answer)
            active.add(shard)
            if shard.open() is not None:
                active.remove(shard)
                shard.guard.close()
                finished(shard)
            elif not shard.todo:
                enqueue(shard)
            else:
                for q in shard.todo:
                    owners[q['question_id']] = shard
                    yield q

    def observe(kind, qid, *args):
        if qid not in owners: raise ValueError('Call outside the active shard stream')
        owners[qid].attempt.call(kind, qid, *args)

    def collect_ready(wait=False):
        # One worker processes submissions in order. Never wait during decoding.
        while futures and (wait or futures[0].done()):
            try:
                futures.pop(0).result()
            except PendingGrades as exc:
                deferred.append(str(exc))

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix='paper-seal') as worker:
        try:
            todo = questions()
            first = next(todo, None)
            if first is not None:
                for answer in generate(chain((first,), todo), observe):
                    shard = owners.pop(answer['question_id'], None)
                    if shard is None: raise ValueError('Unexpected or repeated generator output')
                    shard.save(answer)
                    if not shard.pending: enqueue(shard)
                    collect_ready()
                if owners or active or next(todo, None) is not None:
                    raise RuntimeError('Backend returned incomplete work')
            collect_ready(wait=True)
        except BaseException as exc:
            for shard in active: shard.fail(exc)
            raise
    if deferred:
        raise PendingGrades(f'{len(deferred)} shards pending. {deferred[0]}')


def validated_grades(cell,expected_questions,identity):
    result=[]
    for i in range(0,len(expected_questions),25):
        p=Path(cell)/'shards'/f's{i//25:04d}'
        check_seal(p,identity,questions=expected_questions[i:i+25])
        q=[r['question_id'] for r in expected_questions[i:i+25]]
        if [r['question_id'] for r in json_rows(p/'expected_keys.jsonl')]!=q:raise ValueError('Panel slice differs')
        result+=json_rows(p/'grades.jsonl')
    return result

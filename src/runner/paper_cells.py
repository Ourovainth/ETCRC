"""Recoverable batched validation/test cells; publication requires every expected grade."""
from pathlib import Path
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


def run_shard(folder,ident,shard_index,questions,generate,grade,*,execution=None,validate_answer=None):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    ids=[q['question_id'] for q in questions]
    by_id={q['question_id']:q for q in questions}
    root=next((x for x in folder.parents if (x/'release').is_dir()),None)
    if not ids or len(set(ids))!=len(ids): raise ValueError('Expected unique question IDs')
    with lock(folder/'.work.lock'):
        expected=[dict(ident,question_id=q) for q in ids]
        if (folder/'COMPLETE.json').exists():
            seal=check_seal(folder,ident,questions=questions)
            if json_rows(folder/'expected_keys.jsonl')!=expected:raise ValueError('Changed assignment')
            if validate_answer is not None:
                from collections import defaultdict
                calls,events=defaultdict(list),defaultdict(list)
                for c in json_rows(folder/'calls.jsonl'):calls[c['question_id']].append(c)
                for e in json_rows(folder/'events.jsonl'):events[e['question_id']].append(e)
                for a in json_rows(folder/'answers.jsonl'):
                    qid=a['question_id']
                    validate_answer(by_id[qid],dict(a,calls=list(restore_calls(a,calls[qid])),events=events[qid]))
            return seal
        method=shard_method(ident)
        fidelity={}
        if method in BASELINES:
            if root is None:raise ValueError('Missing campaign fidelity evidence')
            live_fidelity(root,ident['model_key'],method,ident['release_digest'],[(execution or {}).get('host_digest')])
        once(folder/'assignment.json',dict(identity=ident,questions=[question_digest(q) for q in questions]))
        def cached(qid,name):return folder/'progress'/digest(qid)/(name+'.json')
        todo=[q for q in questions if not cached(q['question_id'],'answer').exists()]
        generated={q['question_id'] for q in todo}
        # Recovery after a hard stop between recording timing and publishing the seal.
        for old in (folder/'attempt_runs').glob('*/end.json'):
            prev=read(old)
            if prev['status']=='complete':put(old,dict(prev,status='completed_before_seal'))
        attempt=Attempt(folder,execution)
        try:
            if todo:
                pending={q['question_id'] for q in todo}
                for a in (generate(todo,attempt.call) if execution is not None else generate(todo)):
                    qid=a['question_id']
                    if qid not in pending:raise ValueError('Unexpected or repeated generator output')
                    pending.remove(qid);total(a)
                    _route(ident,a,by_id[qid])
                    if not a.get('calls') or 'events' not in a or 'visible' not in a:raise ValueError('Missing generation ledger')
                    for role,field in (('main','G_main'),('probe','G_probe'),('estimate','G_estimate')):
                        if sum(len(c['ids']) for c in a['calls'] if c['role']==role)!=a[field]:
                            raise ValueError(f'Call ledger differs for {role}')
                    if any(c['role'] not in ('main','probe','estimate') for c in a['calls']):raise ValueError('Unknown call role')
                    if execution is None:
                        for i,c in enumerate(a['calls']):
                            rid=digest([qid,i]);attempt.call('start',qid,rid,c['role']);attempt.call('end',qid,rid,c['role'],len(c['ids']))
                    if validate_answer is not None:validate_answer(by_id[qid],a)
                    a=dict(a,execution_attempt_id=attempt.where.name)
                    put(cached(qid,'answer'),a)
                    attempt.event('answer',qid)
                if pending:raise RuntimeError('Backend returned incomplete work')
            answers=[];calls=[];events=[];grades=[]
            for q in questions:
                qid=q['question_id'];raw=cached(qid,'answer').read_bytes()
                cached_hash=hashlib.sha256(raw).hexdigest()
                a=json.loads(raw);del raw
                gp=cached(qid,'grade')
                g=read(gp) if gp.exists() else None
                if a.get('question_id')!=qid:raise ValueError('Cached answer question mismatch')
                _route(ident,a,q)
                if validate_answer is not None and qid not in generated:validate_answer(q,a)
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
        except BaseException as e:
            attempt.finish('failed')
            put(folder/'attempts'/f'{time.time_ns()}.json',dict(error=type(e).__name__,detail=str(e)))
            raise


def validated_grades(cell,expected_questions,identity):
    result=[]
    for i in range(0,len(expected_questions),25):
        p=Path(cell)/'shards'/f's{i//25:04d}'
        check_seal(p,identity,questions=expected_questions[i:i+25])
        q=[r['question_id'] for r in expected_questions[i:i+25]]
        if [r['question_id'] for r in json_rows(p/'expected_keys.jsonl')]!=q:raise ValueError('Panel slice differs')
        result+=json_rows(p/'grades.jsonl')
    return result

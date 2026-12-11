"""Recoverable batched validation/test cells; publication requires every expected grade."""
from pathlib import Path
import time
import shutil
from .paper_store import canonical,digest,file_hash,json_rows,lock,once,put,put_rows,read

FILES=('expected_keys.jsonl','answers.jsonl','calls.jsonl','events.jsonl','grades.jsonl','errors.jsonl')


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


def check_seal(folder,identity=None):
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
    return receipt


def run_shard(folder,ident,shard_index,questions,generate,grade):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    ids=[q['question_id'] for q in questions]
    if not ids or len(set(ids))!=len(ids): raise ValueError('Expected unique question IDs')
    with lock(folder/'.work.lock'):
        expected=[dict(ident,question_id=q) for q in ids]
        if (folder/'COMPLETE.json').exists():
            seal=check_seal(folder,ident)
            if json_rows(folder/'expected_keys.jsonl')!=expected:raise ValueError('Changed assignment')
            return seal
        once(folder/'assignment.json',dict(identity=ident,questions=ids))
        def cached(qid,name):return folder/'progress'/digest(qid)/(name+'.json')
        todo=[q for q in questions if not cached(q['question_id'],'answer').exists()]
        try:
            if todo:
                pending={q['question_id'] for q in todo}
                for a in generate(todo):
                    qid=a['question_id']
                    if qid not in pending:raise ValueError('Unexpected or repeated generator output')
                    pending.remove(qid);total(a)
                    if not a.get('calls') or 'events' not in a or 'visible' not in a:raise ValueError('Missing generation ledger')
                    for role,field in (('main','G_main'),('probe','G_probe'),('estimate','G_estimate')):
                        if sum(len(c['ids']) for c in a['calls'] if c['role']==role)!=a[field]:
                            raise ValueError(f'Call ledger differs for {role}')
                    if any(c['role'] not in ('main','probe','estimate') for c in a['calls']):raise ValueError('Unknown call role')
                    put(cached(qid,'answer'),a)
                if pending:raise RuntimeError('Backend returned incomplete work')
            answers=[];calls=[];events=[];grades=[]
            for q in questions:
                qid=q['question_id'];a=read(cached(qid,'answer'))
                gp=cached(qid,'grade')
                g=read(gp) if gp.exists() else None
                if g is None or g.get('correct') is None:
                    g=grade(q,a)
                    if g.get('question_id')!=qid:raise ValueError('Grader question mismatch')
                    put(gp,g)
                ai={k:v for k,v in a.items() if k not in ('calls','events')}
                answers.append(dict(ai,total_tokens=total(a)))
                for i,c in enumerate(pack_calls(a)):
                    calls.append(dict(c,question_id=qid,ledger_call_index=i))
                for i,e in enumerate(a['events']):events.append(dict(e,question_id=qid,event_index=i))
                grades.append(dict(g,total_tokens=total(a),repeat=ident['repeat'],answer_sha256=digest(answers[-1]),
                                   grader_release=ident['release_digest']))
            log=folder/'attempts'
            errors=[read(p) for p in sorted(log.glob('*.json'))]+[g for g in grades if g['correct'] is None]
            for filename,rows in zip(FILES,(expected,answers,calls,events,grades,errors)):put_rows(folder/filename,rows)
            if any(g['correct'] not in (0,1) for g in grades):
                raise RuntimeError('Pending grade; generation preserved. Inspect errors.jsonl before retrying.')
            seal=dict(schema='paper-shard-v2',shard_id=shard_index,identity=ident,count=len(expected),
                      file_sha256={n:file_hash(folder/n) for n in FILES})
            put(folder/'COMPLETE.json',seal)
            check_seal(folder,ident)
            # Only compact the working copies from this shard, after the permanent ledgers validate.
            shutil.rmtree(folder/'progress',ignore_errors=True)
            return seal
        except Exception as e:
            put(folder/'attempts'/f'{time.time_ns()}.json',dict(error=type(e).__name__,detail=str(e)))
            raise


def validated_grades(cell,expected_questions,identity):
    result=[]
    for i in range(0,len(expected_questions),25):
        p=Path(cell)/'shards'/f's{i//25:04d}'
        check_seal(p,identity)
        q=[r['question_id'] for r in expected_questions[i:i+25]]
        if [r['question_id'] for r in json_rows(p/'expected_keys.jsonl')]!=q:raise ValueError('Panel slice differs')
        result+=json_rows(p/'grades.jsonl')
    return result

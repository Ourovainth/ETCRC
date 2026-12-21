"""Frozen E5 single-action intervention and E6 end-to-end timing workflows."""
from contextlib import contextmanager, ExitStack
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import unicodedata
import uuid

from .cli import locked
from .paper_repeats import N_REPEATS, REPEATS, SEEDS, seed_for_repeat

DATASETS = ('MATH500','AMC23','AIME24','AIME25','GPQA_D')
METHODS = ('Vanilla','NoThinking','TALE-EP','DEER','CGRS','ETCRC')


def _json(x):
    return json.dumps(x, ensure_ascii=False, separators=(',', ':'), sort_keys=True, allow_nan=False)


def _hash(x):
    return hashlib.sha256(_json(x).encode()).hexdigest()


def _filehash(path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        while data := f.read(1024*1024):
            h.update(data)
    return h.hexdigest()


def _save(path, x):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent/('.'+uuid.uuid4().hex+'.tmp')
    tmp.write_text(_json(x)+'\n', encoding='utf-8')
    os.replace(tmp, path)


def _read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _panel(protocol_dir, key):
    base = Path(protocol_dir)
    spec = _read(base/'protocol.json')['panels'][key]
    source = base/spec['file']
    if _filehash(source) != spec['sha256']:
        raise ValueError('panel digest mismatch')
    with source.open(encoding='utf-8-sig', newline='') as f:
        return spec, list(csv.DictReader(f))


def load_e5_pool(protocol_dir, parquet_dir):
    from pyarrow.parquet import read_table
    from treecore.evaluation import last_boxed
    spec, index = _panel(protocol_dir, 'e5_candidate_pool')
    tables, seen, frozen = {}, set(), []
    for name, digest in spec['source_sha256'].items():
        p = Path(parquet_dir)/name
        if _filehash(p) != digest:
            raise ValueError(f'MATH source mismatch {p}')
        tables[name] = read_table(p, columns=['problem', 'solution']).to_pylist()
    for i, entry in enumerate(index, 1):
        question_id = entry['question_id']
        row = tables[entry['source_file']][int(entry['source_row_zero_based'])]
        norm = ' '.join(unicodedata.normalize('NFKC',row['problem']).split())
        if (int(entry['pool_order']) != i or question_id in seen
                or hashlib.sha256(norm.encode()).hexdigest() != entry['normalized_question_sha256']):
            raise ValueError(f'E5 source/index mismatch for {question_id}')
        reference = last_boxed(row['solution'])
        if reference is None and r'\boxed ' in row['solution']:
            # The locked MATH source also uses TeX's unbraced one-token argument.
            import re
            m = re.search(r'\\boxed\s+([0-9A-Za-z])\$',row['solution'])
            reference = m.group(1) if m else None
        if reference is None:
            raise ValueError(f'cannot extract frozen reference for {question_id}')
        seen.add(question_id)
        frozen.append(dict(entry, pool_order=i, question=row['problem'], reference=reference, dataset='math'))
    if len(frozen) != 500:
        raise ValueError('expected frozen 500-question pool')
    return frozen


def load_e6_panel(protocol_dir, evaluation_rows):
    _, index = _panel(protocol_dir,'e6_timing')
    by_id = {q['question_id']:q for q in evaluation_rows}
    chosen = []
    for i, item in enumerate(index):
        if item['dataset'] != DATASETS[i%5] or int(item['timing_order']) != i+1:
            raise ValueError('invalid frozen timing panel')
        chosen.append(dict(by_id[item['question_id']], timing_order=i+1, paper_dataset=item['dataset']))
    if len({q['question_id'] for q in chosen}) != 50:
        raise ValueError('expected 50 different timing questions')
    return chosen


def pick_event(model, qid, events):
    return min(events, key=lambda e:(_hash(['etcrc-paper-v0.2','e5-event',2026121115,model,qid,e['step']]),e['step']))


class E5Backend:
    def __init__(self,runtime,profile,archive_dir,checkpoint,batch_size=8,encode_prompt=None):
        self.rt, self.profile, self.base = runtime,profile,Path(archive_dir).absolute()
        self.checkpoint, self.batch_size, self.encode_prompt = checkpoint,batch_size,encode_prompt

    @contextmanager
    def session(self, seed):
        from .paper_tree import NaturalEngine
        from .policy import Actor
        engine = NaturalEngine(self.rt,self.profile.get("source",self.profile),self.base,batch_size=self.batch_size,seed=seed)
        try:
            yield _NaturalE5(engine,self.base,self.profile,Actor(self.checkpoint),self.encode_prompt)
        finally:
            engine.close()
            del engine
            import gc
            gc.collect()


class _NaturalE5:
    def __init__(self,engine,base,profile,actor,encode_prompt):
        self.engine,self.base,self.profile,self.actor,self.encode_prompt = engine,base,profile,actor,encode_prompt

    def request(self,q,prompt,prefix,history,capture,limit=None):
        uid = uuid.uuid4().hex
        return dict(id=uid,prompt_token_ids=prompt,prefix_ids=prefix,history=history,
                    folder=str(self.base/'objects'/uid),capture=capture,
                    **({'max_new_tokens':limit} if limit is not None else {}))

    def trunks(self, questions):
        prompts = [self.encode(q) for q in questions]
        reqs = [self.request(q,p,[],[],True) for q,p in zip(questions,prompts)]
        return [dict(result,prompt_token_ids=p) for p,result in zip(prompts,self.engine.run_batch(reqs),strict=True)]

    def encode(self,q):
        if 'prompt_token_ids' in q:
            return q['prompt_token_ids']
        if self.encode_prompt is None:
            from .cli import encode
            return encode(self.engine.tokenizer,self.profile,q['question'])
        return list(self.encode_prompt(self.engine.tokenizer,q))

    def score(self, event):
        import numpy as np
        hidden = event['observation']['hidden']
        path = (self.base/hidden['file']).resolve()
        if not path.is_relative_to(self.base.resolve()):raise ValueError('hidden outside E5 archive')
        if _filehash(path) != hidden['sha256']:
            raise ValueError('hidden digest mismatch')
        return self.actor.predict(np.fromfile(path,dtype='<f4'))

    def pair(self,q,point):
        prompt, pre, hist = (point[k] for k in ('prompt_token_ids','prefix_ids','history'))
        arms=('A','S')
        replays=self.engine.run_batch([self.request(q,prompt,pre,hist,True,1) for _ in arms])
        eos = self.engine.eos
        follow, results = [], {}
        for arm,observed in zip(arms,replays,strict=True):
            def signature(row):
                if len(row['events'])!=1:return None
                ev=row['events'][0]
                return (ev['step'],ev['candidate_token_id'],ev['observation']['logit_features']['suppression_alternative_id'])
            expected=(point['step'],point['candidate'],point['alternative'])
            initial=None
            if signature(observed)!=expected:
                initial=observed
                observed=self.engine.run_batch([self.request(q,prompt,pre,hist,True,1)])[0]
                if signature(observed)!=expected:
                    raise ValueError(f'candidate drift after singleton replay: expected {expected}, batch {signature(initial)}, singleton {signature(observed)}')
            e=observed['events'][0]
            _,cand,alt=expected
            tok=cand if arm=='A' else alt
            after=hist + [dict(step=e['step'],candidate_token_id=cand)]
            ids = pre+[tok]
            if len(ids) < 16384 and tok not in eos:
                follow.append((arm,self.request(q,prompt,ids,after,False)))
            results[arm] = dict(prompt_token_ids=prompt,output_ids=ids,action_token=tok,
                                requested_action=arm,effective_action='S' if tok!=cand else 'A',replay=observed,
                                physically_generated_after_action=0,initial_drift_replay=initial)
        if follow:
            for (arm,req),r in zip(follow,self.engine.run_batch([req for _,req in follow]),strict=True):
                results[arm]['output_ids'] += r['token_ids']
                results[arm].update(continuation=r,physically_generated_after_action=len(r['token_ids']))
        for arm,r in results.items():
            ids = r['output_ids']
            term = 'EOS' if ids[-1] in eos else 'MAX_NEW_TOKENS'
            if len(ids)>16384 or (term=='MAX_NEW_TOKENS' and len(ids)!=16384):
                raise ValueError('unexplained E5 termination')
            text = self.engine.tokenizer.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
            visible=self.engine.tokenizer.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
            r.update(visible=visible,text=text,source_new_tokens=r['physically_generated_after_action'] + 1 + int(r['initial_drift_replay'] is not None),termination=term,G_main=len(ids),G_probe=0,
                     G_estimate=0,forced_close=False,question_id=q['question_id'])
        return results


def _point(model,q,trunk,engine):
    events = trunk['events']
    if not events:
        return None
    ev = pick_event(model,q['question_id'],events)
    at = ev['step']
    if not 0<=at<len(trunk['token_ids']) or trunk['token_ids'][at]!=ev['candidate_token_id']:
        raise ValueError('E5 candidate/trunk mismatch')
    score = float(engine.score(ev))
    if not 0<=score<=1:
        raise ValueError('non-probability E5 score')
    p = dict(question_id=q['question_id'],pool_order=q['pool_order'],step=at,p_S=score,
             candidate=ev['candidate_token_id'],alternative=ev['observation']['logit_features']['suppression_alternative_id'],
             history=[dict(step=e['step'],candidate_token_id=e['candidate_token_id']) for e in events if e['step']<at],
             remaining_budget=16384-at,thinking=True,prompt_token_ids=trunk['prompt_token_ids'],
             prefix_ids=trunk['token_ids'][:at],observation=ev['observation'])
    return dict(p,checkpoint_key=_hash([model,q['question_id'],p['prompt_token_ids'],p['prefix_ids'],at])[:32])


def summarize_e5(points,pairs):
    expected = {(p['checkpoint_key'],r) for p in points for r in REPEATS}
    actual = {(p['checkpoint_key'],p['repeat']) for p in pairs}
    if actual!=expected or len(pairs)!=len(expected):
        raise ValueError(f'E5 requires {N_REPEATS} independent pairs per frozen prefix')
    bins = []
    for i in range(4):
        members = {p['checkpoint_key'] for p in points if (p['p_S']>=0 if i==0 else p['p_S']>i/4) and p['p_S']<=(i+1)/4}
        group = [p for p in pairs if p['checkpoint_key'] in members]
        a = sum(p['A_correct'] and not p['S_correct'] for p in group)
        s = sum(p['S_correct'] and not p['A_correct'] for p in group)
        diff = [p['A_tokens']-p['S_tokens'] for p in group if p['A_correct'] and p['S_correct']]
        bins.append(dict(lower=i/4,upper=(i+1)/4,lower_inclusive=i==0,prefixes=len(members),pairs=len(group),
                         only_A=a,only_S=s,both_correct=len(diff),only_A_rate=a/len(group) if group else None,
                         only_S_rate=s/len(group) if group else None,both_correct_mean_tokens_saved=sum(diff)/len(diff) if diff else None))
    return dict(prefixes=len(points),pairs=len(pairs),before_close_boundary=sum(p['step']<9830 for p in points),
                at_or_after_close_boundary=sum(p['step']>=9830 for p in points),bins=bins)


def _prefill_link(root,host,instance):
    import re
    if not isinstance(host,str) or not re.fullmatch('[0-9a-f]{64}',host) or not re.fullmatch('[0-9a-f]{32}',instance):
        raise ValueError('invalid engine prefill locator')
    rel=f'release/hosts/{host}/prefill/{instance}.json'
    return {rel:_filehash(Path(root)/rel)}


def run_e5(root, model, pool, backend, *, grade, repeat_seeds, identity):
    if model not in ('qwen3-8b','deepseek-r1-distill-llama-8b') or tuple(repeat_seeds)!=SEEDS:
        raise ValueError('invalid E5 model or seeds')
    pool=list(pool)
    if len(pool)!=500 or [q['pool_order'] for q in pool]!=list(range(1,501)) or len({q['question_id'] for q in pool})!=500:
        raise ValueError('expected frozen pool in global order')
    base = Path(root)/'E5_score'/model
    panel=base/'panel'
    panel.mkdir(parents=True,exist_ok=True)
    identity=dict(identity)
    execution=dict(host_digest=identity.pop('host_digest',None),command=list(sys.argv),concurrency=backend.batch_size)
    def provenance(eng):
        if not execution['host_digest']:return dict(execution=execution)
        receipt=eng.engine.prefill
        if receipt['host_digest']!=execution['host_digest']:raise ValueError('wrong E5 engine prefill host')
        return dict(execution=dict(execution,engine_instance=receipt['engine_instance']),
                    engines=[[execution['host_digest'],receipt['engine_instance']]],
                    engine_file_sha256=_prefill_link(root,execution['host_digest'],receipt['engine_instance']))
    identity=dict(identity,pool_index_digest=_hash([(q['question_id'],q['pool_order']) for q in pool]),pool_digest=_hash(pool),profile='collect_natural_b16384',model_key=model)
    with locked(base/'.run.lock'):
        bind = panel/'identity.json'
        if bind.exists() and _read(bind)!=identity:
            raise ValueError('E5 identity changed')
        _save(bind,identity)
        pool_file=panel/'pool.json'
        if pool_file.exists() and _hash(_read(pool_file))!=identity['pool_digest']:raise ValueError('changed E5 frozen pool')
        if not pool_file.exists():_save(pool_file,pool)
        points=[]
        scanned=0
        selected_file=panel/'selected.json'
        if selected_file.exists():
            frozen=_read(selected_file)
            scanned=frozen['scanned']
            proofs=frozen['candidate_sha256']
            if sorted(proofs)!=[f'candidate-{i:04d}.json' for i in range(1,scanned+1)]:
                raise ValueError('missing E5 candidate provenance')
            for i,(q,(name,h)) in enumerate(zip(pool[:scanned],sorted(proofs.items()),strict=True),1):
                f=panel/name
                if _filehash(f)!=h:raise ValueError('changed frozen candidate record')
                record=_read(f)
                if record['question_id']!=q['question_id'] or record['pool_order']!=i:raise ValueError('changed frozen candidate order')
                if record['point'] is not None:points.append(record['point'])
            if points!=frozen['points'] or len(points)>100 or (len(points)<100 and scanned!=500):
                raise ValueError('changed E5 selection')
        else:
            with ExitStack() as stack:
                eng=None
                for start in range(0,len(pool),backend.batch_size):
                    batch=pool[start:start+backend.batch_size]
                    def fn(q): return panel/f"candidate-{q['pool_order']:04d}.json"
                    todo=[q for q in batch if not fn(q).exists()]
                    try:
                        if todo and eng is None:eng=stack.enter_context(backend.session(SEEDS[0]))
                        rows=eng.trunks(todo) if todo else []
                        for q,trunk in zip(todo,rows,strict=True):
                            point=_point(model,q,trunk,eng)
                            _save(fn(q),dict(**provenance(eng),question_id=q['question_id'],pool_order=q['pool_order'],point=point,trunk=trunk))
                    except Exception as exc:
                        _save(panel/f'error-{time.time_ns()}.json',dict(questions=[q['question_id'] for q in todo],error=repr(exc)))
                        raise
                    for q in batch:
                        row=_read(fn(q))
                        if row['question_id']!=q['question_id']:
                            raise ValueError('cached candidate identity mismatch')
                        scanned+=1
                        if row['point'] is not None:
                            points.append(row['point'])
                        if len(points)==100:
                            break
                    if len(points)==100:
                        break
            _save(panel/'selected.json',dict(points=points,scanned=scanned,no_event=scanned-len(points),target=100,shortfall=100-len(points),
                     candidate_sha256={f'candidate-{i:04d}.json':_filehash(panel/f'candidate-{i:04d}.json') for i in range(1,scanned+1)}))
        questions={q['question_id']:q for q in pool}
        pairs=[]
        for repeat,seed in zip(REPEATS, SEEDS):
            with ExitStack() as stack:
                eng=None
                for p in points:
                    key=p['checkpoint_key']
                    q=questions[p['question_id']]
                    dest=base/'paired'/f'r{repeat:02d}'/key
                    pair=dict(checkpoint_key=key,repeat=repeat)
                    files=[dest/a/'answer.json' for a in ('A','S')]
                    try:
                        if (dest/'COMPLETE.json').is_file():
                            pair=_read(dest/'COMPLETE.json')
                            if (pair['repeat']!=repeat or pair['checkpoint_key']!=key or
                                    any(_filehash(dest/rel)!=h for rel,h in pair['files'].items())):
                                raise ValueError('changed E5 pair seal')
                            pairs.append(pair)
                            continue
                        if not all(f.exists() for f in files):
                            if eng is None:eng=stack.enter_context(backend.session(seed))
                            results=eng.pair(q,p)
                            for a,f in zip(('A','S'),files):
                                if f.exists():continue
                                _save(f,dict(results[a],**provenance(eng),arm=a,repeat=repeat,seed=seed,checkpoint_key=key,p_S=p['p_S'],identity=identity))
                        for a,f in zip(('A','S'),files):
                            r=_read(f)
                            if (r['checkpoint_key'],r['repeat'],r['arm'],r['identity'],r['seed'])!=(key,repeat,a,identity,seed):
                                raise ValueError('paired answer identity mismatch')
                            grade_file=f.parent/'grade.json'
                            binding=dict(question_id=q['question_id'],reference=q.get('reference'),
                                         answer_sha256=_filehash(f),grader_release=identity.get('release_digest'))
                            g=_read(grade_file) if grade_file.exists() else {}
                            if (not isinstance(g,dict) or g.get('correct') not in (0,1)
                                    or any(k not in g or g[k]!=v for k,v in binding.items())):
                                g=grade(q,r)
                                if g.get('question_id',q['question_id'])!=q['question_id']:raise ValueError('E5 grade linked to wrong question')
                                g=dict(g,**binding)
                                g['correct']=g.get('correct',g.get('score',g.get('accuracy')))
                                _save(grade_file,g)
                            c=g['correct']
                            if c not in (0,1):
                                raise ValueError('unresolved E5 grade')
                            pair[a+'_correct']=int(c)
                            pair[a+'_tokens']=r['G_main']
                        _save(dest/'COMPLETE.json',dict(pair,files={str(f.relative_to(dest)):_filehash(f) for f in (*files,*(f.parent/'grade.json' for f in files))}))
                    except Exception as exc:
                        _save(dest/f'error-{time.time_ns()}.json',dict(question_id=q['question_id'],error=repr(exc)))
                        raise
                    pairs.append(pair)
        summary=summarize_e5(points,pairs)
        _save(base/'summary.json',summary)
        return summary


class E6Backend:
    def __init__(self,runtime,model,checkpoint=None):
        self.runtime,self.model,self.checkpoint=runtime,model,checkpoint

    def session(self,seed,concurrency):
        from .paper_online import Online
        return Online(self.runtime,self.model,concurrency=concurrency,seed=seed)


def method_order(repeat):
    if repeat not in REPEATS:
        raise ValueError('invalid repeat')
    k=repeat-1
    return METHODS[k:]+METHODS[:k]


def _percentile(values, p):
    vs=sorted(values)
    x=(len(vs)-1)*p
    return vs[math.floor(x)]*(1-(x%1))+vs[math.ceil(x)]*(x%1)


class GPUMonitor:
    """Poll device-level used memory on assigned GPU(s), with the sampling method in the receipt."""
    def __init__(self,devices):
        self.devices=devices
        self.peak={}
        self.process_samples=[]
        self.n=0
        self.error=None
        self.done=threading.Event()

    def sample(self):
        cmd=['nvidia-smi','--query-gpu=uuid,memory.used','--format=csv,noheader,nounits']
        if self.devices is not None:
            cmd+=['-i',str(self.devices)]
        out=subprocess.check_output(cmd,text=True,timeout=10)
        vals={k.strip():int(v.strip()) for k,v in (line.split(',') for line in out.splitlines())}
        if not vals:
            raise RuntimeError('no assigned GPU')
        for k,v in vals.items():
            self.peak[k]=max(self.peak.get(k,0),v)
        proc_cmd=['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits']
        raw=subprocess.check_output(proc_cmd,text=True,timeout=10)
        records=[]
        for line in raw.splitlines():
            uuid,pid=(v.strip() for v in line.split(','))
            if uuid not in vals:continue
            ancestor=int(pid)
            seen=set()
            while ancestor>1 and ancestor!=os.getpid() and ancestor not in seen:
                seen.add(ancestor)
                try:ancestor=int(Path(f'/proc/{ancestor}/stat').read_text().rsplit(')',1)[1].split()[1])
                except (FileNotFoundError,PermissionError):break
            records.append(dict(gpu=uuid,pid=int(pid),owned=ancestor==os.getpid()))
        self.process_samples.append(dict(utc_ns=time.time_ns(),processes=records,
            exclusive=all(r['owned'] for r in records) and set(vals)=={r['gpu'] for r in records}))
        self.n+=1

    def sample_if_available(self,phase):
        try:
            self.sample()
        except Exception as exc:
            message=f'{phase} GPU query failed: {exc!r}'
            self.error=f'{self.error}; {message}' if self.error else message
            return False
        return True

    def poll(self):
        while not self.done.wait(.2):
            if not self.sample_if_available('periodic'):
                return

    def __enter__(self):
        self.sample_if_available('initial')
        self.thread=threading.Thread(target=self.poll,daemon=True)
        self.thread.start()
        return self

    def __exit__(self,*args):
        self.done.set()
        self.thread.join()
        self.sample_if_available('final')

    def report(self):
        return dict(peak_used_MiB_by_device=self.peak,samples=self.n,error=self.error,
                    process_samples=self.process_samples,exclusive=not self.error and all(s['exclusive'] for s in self.process_samples),
                    source='nvidia-smi device memory.used sampled every 0.2s plus command time')


def _verify_timing_calls(row):
    counts=dict(main=0,probe=0,estimate=0)
    main=[]
    if not row['calls']:raise ValueError('missing timing calls')
    for i,call in enumerate(row['calls']):
        ids=call['output_ids']
        if (call['call_id']!=f'c{i:04d}' or call['role'] not in counts or not isinstance(ids,list)
                or not ids or ids!=call['ids'] or any(type(t)!=int or t<0 for t in ids)):
            raise ValueError('invalid timing call ledger')
        counts[call['role']]+=len(ids)
        if call['role']=='main':main.extend(ids)
    if main!=row['output_ids'] or len(main)>16384 or any(counts[k]!=row['G_'+k] for k in counts):
        raise ValueError('timing token ledger differs')


def _timing_summary(rows,concurrency):
    for row in rows:_verify_timing_calls(row)
    starts=[r['started_ns'] for r in rows]
    ends=[r['finished_ns'] for r in rows]
    if any(b<=a for a,b in zip(starts,ends)):
        raise ValueError('invalid monotonic request times')
    wall=(max(ends)-min(starts))*1e-9
    lat=[(b-a)*1e-9 for a,b in zip(starts,ends)]
    active=peak=0
    for _,delta in sorted([(a,1) for a in starts]+[(b,-1) for b in ends]):
        active+=delta
        peak=max(peak,active)
    counts={k:sum(r[k] for r in rows) for k in ('G_main','G_estimate','G_probe')}
    if any(type(r[k])!=int or r[k]<0 for r in rows for k in counts):
        raise ValueError('invalid generation cost')
    total=sum(counts.values())
    return dict(requests=len(rows),requested_concurrency=concurrency,actual_peak_concurrency=peak,
                comparable=peak==concurrency,start_perf_counter_ns=min(starts),end_perf_counter_ns=max(ends),
                wall_seconds=wall,latency_median_seconds=_percentile(lat,.5),latency_p95_seconds=_percentile(lat,.95),
                questions_per_hour=len(rows)*3600/wall,generated_tokens=total,generated_tokens_per_second=total/wall,
                token_components=counts)


def run_e6(root, model, method, concurrency, repeat, panel, backend, *, seed, hardware, identity):
    if model not in ('qwen3-8b','qwen3-32b') or method not in METHODS or concurrency not in (1,8):
        raise ValueError('invalid E6 block')
    order=method_order(repeat)
    if seed!=seed_for_repeat(repeat):
        raise ValueError('wrong repeat seed')
    if not hardware:
        raise ValueError('E6 requires recorded hardware')
    panel=list(panel)
    ids=[q['question_id'] for q in panel]
    if len(ids)!=50 or len(set(ids))!=50 or any(q.get('timing_order')!=i+1 or q['paper_dataset']!=DATASETS[i%5] for i,q in enumerate(panel)):
        raise ValueError('E6 requires the complete ordered 50-question block')
    base=Path(root)/'E6_runtime'/model
    dest=base/method/f'c{concurrency:02d}'/f'r{repeat:02d}'
    dest.mkdir(parents=True,exist_ok=True)
    with locked(base/'.timing.lock'):
        hw=base/'hardware.json'
        if hw.exists() and _read(hw)!=hardware:
            raise ValueError('hardware changed for this backbone')
        _save(hw,hardware)
        from .paper_fidelity_receipt import live_fidelity
        fidelity=live_fidelity(root,model,method,identity['release_digest'],[identity['host_digest']])
        task=dict(identity=identity,model=model,method=method,repeat=repeat,seed=seed,
                  panel_digest=_hash(panel),concurrency=concurrency,hardware=hardware)
        seal=dest/'COMPLETE.json'
        if seal.exists():
            prior=_read(seal)
            if prior.get('fidelity_file_sha256',{})!=fidelity or prior['task']!=task or any(_filehash(dest/p)!=h for p,h in prior['files'].items()):
                raise ValueError('E6 sealed timing block mismatch')
            return prior
        attempt=dest/'attempts'/uuid.uuid4().hex
        attempt.mkdir(parents=True)
        rows=[]
        setup_start=time.perf_counter_ns()
        try:
            with backend.session(seed,concurrency) as engine:
                prepared=engine.prepare_timing(method,backend.checkpoint)
                prefill=engine.prefill
                _save(attempt/'prefill.json',prefill)
                init_s=(time.perf_counter_ns()-setup_start)*1e-9
                warm=[dict(question_id='synthetic-e6-warmup',dataset='math',question='Calculate the sum of the integers from 1 through 12.',reference='78')]
                opts=dict(repeat=repeat,checkpoint=backend.checkpoint,concurrency=concurrency)
                warm_t=time.perf_counter_ns()
                warmed=list(engine.run(method,warm,stage='E6',**opts))
                if len(warmed)!=1 or warmed[0]['question_id']!=warm[0]['question_id']:
                    raise ValueError('warmup did not complete')
                warm_s=(time.perf_counter_ns()-warm_t)*1e-9
                _save(attempt/'warmup.json',dict(question=warm[0],output=warmed[0],seconds=warm_s))
                if engine.reset_prefix_cache() is False:
                    raise RuntimeError('could not reset prefix cache after warmup')
                monitor=(backend.monitor() if hasattr(backend,'monitor') else
                         GPUMonitor(os.environ.get('CUDA_VISIBLE_DEVICES') or backend.runtime.get('gpu')))
                with monitor:
                    utc_begin=time.time_ns()
                    for row in engine.run(method,panel,stage='E6',**opts):
                        rows.append(row)
                    utc_end=time.time_ns()
                if {r['question_id'] for r in rows}!=set(ids) or len(rows)!=50:
                    raise ValueError('incomplete or duplicated timed block')
                if [r['question_id'] for r in sorted(rows,key=lambda r:r['started_ns'])]!=ids:
                    raise ValueError('timed arrival order differs from panel')
                result=_timing_summary(rows,concurrency)
                memory=monitor.report()
                result['comparable'] &= bool(memory['exclusive'])
                result.update(memory=memory,prepared=prepared,engine_instance=prefill['engine_instance'],cache_at_start='reset after drained synthetic warmup',init_seconds=init_s,
                              warmup_seconds=warm_s,utc_begin_ns=utc_begin,utc_end_ns=utc_end,method_order=order,
                              position_in_method_order=order.index(method)+1,arrival_order=ids)
                if result['actual_peak_concurrency']>concurrency:
                    raise ValueError('backend exceeded requested in-flight questions')
                if not result['comparable']:
                    result['load_exception']='target concurrency or sampled GPU exclusivity unverified'
                _save(attempt/'answers.json',rows)
                _save(attempt/'timing.json',result)
                files={str(f.relative_to(dest)):_filehash(f) for f in sorted(attempt.glob('*.json'))}
                record=dict(task=task,fidelity_file_sha256=fidelity,files=files,summary=result,engines=[[identity['host_digest'],prefill['engine_instance']]],
                            engine_file_sha256=_prefill_link(root,identity['host_digest'],prefill['engine_instance']),execution=dict(command=list(sys.argv),
                            concurrency=concurrency,host_digest=identity.get('host_digest')))
                _save(seal,record)
                return record
        except BaseException as exc:
            _save(attempt/'interrupted.json',dict(task=task,error=repr(exc),completed_rows=rows))
            raise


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


def has_conflict(root, paths, conflicts):
    for path in paths:
        rel=Path(path).relative_to(root)
        if any(rel==Path(c) or rel in Path(c).parents or Path(c) in rel.parents for c in conflicts):
            return True
    return False


def _verified_points(base,model,identity,selection,ref,score,verify_host):
    from .profiles import PAPER_DIR
    _,pool=_panel(PAPER_DIR,'e5_candidate_pool')
    inventory=ref(base/'panel/pool.json')
    if len(inventory)!=len(pool) or _hash(inventory)!=identity['pool_digest']:raise ValueError('E5 pool digest mismatch')
    for q,entry in zip(inventory,pool,strict=True):
        norm=' '.join(unicodedata.normalize('NFKC',q['question']).split())
        if (any(str(q[k])!=v for k,v in entry.items()) or hashlib.sha256(norm.encode()).hexdigest()!=entry['normalized_question_sha256']):
            raise ValueError('E5 pool differs from locked source index')
    from .profiles import PAPER_MODELS,paper_config
    profile=paper_config(dict(revision=PAPER_MODELS[model]['revision']),model,'collect_natural_b16384')['source']
    eos=set(profile['eos_ids'])
    triggers=set(profile['trigger_ids'])
    ordered=[(q['question_id'],int(q['pool_order'])) for q in pool]
    if identity['pool_index_digest']!=_hash(ordered):raise ValueError('wrong E5 frozen pool')
    scanned=selection['scanned']
    if type(scanned)!=int or not 1<=scanned<=len(pool):raise ValueError('invalid E5 scan length')
    names=[f'candidate-{i:04d}.json' for i in range(1,scanned+1)]
    if sorted(selection['candidate_sha256'])!=names:raise ValueError('incomplete E5 scan proofs')
    points=[]
    for (qid,i),name in zip(ordered,names):
        f=base/'panel'/name
        row=ref(f)
        if _filehash(f)!=selection['candidate_sha256'][name] or (row['question_id'],row['pool_order'])!=(qid,i):
            raise ValueError('wrong E5 candidate order or hash')
        verify_host(row)
        trunk=row['trunk']
        tokens=trunk['token_ids']
        trace=trunk['trace']
        if (not trunk['prompt_token_ids'] or not 0<len(tokens)<=16384 or len(trace)!=len(tokens)
                or tokens[-1] not in eos and len(tokens)!=16384 or eos.intersection(tokens[:-1])):
            raise ValueError('incomplete E5 natural trunk')
        closed=False
        expected=[]
        for step,(token,t) in enumerate(zip(tokens,trace,strict=True)):
            legal=not closed and token in triggers
            if t[0]!=token or t[2]!=token or t[4] or t[5]!=legal:raise ValueError('E5 trunk trace mismatch')
            if legal:expected.append((step,token))
            closed |= token==profile['close_think_id']
        if expected!=[(e['step'],e['candidate_token_id']) for e in trunk['events']]:
            raise ValueError('E5 event inventory differs from committed tokens')
        point=_point(model,row,trunk,score)
        if point is not None and row['point'] and math.isclose(point['p_S'],row['point']['p_S'],abs_tol=1e-7,rel_tol=0):
            # CPU reduction order can vary across hosts. Preserve the emitted probability and its bin.
            if math.ceil(4*point['p_S'])==math.ceil(4*row['point']['p_S']):point['p_S']=row['point']['p_S']
        if point!=row['point']:raise ValueError('E5 candidate selection or score differs')
        if point:points.append(point)
        if len(points)==100 and i!=scanned:raise ValueError('continued after first 100 eligible prefixes')
    if (points!=selection['points'] or len(points)<100 and scanned!=500 or selection['target']!=100
            or selection['shortfall']!=100-len(points) or selection['no_event']!=scanned-len(points)):
        raise ValueError('incomplete E5 selection')
    return points


def verify_timing_payload(f,d,ids=None):
    from .profiles import PAPER_DIR
    task=d['task']
    from .paper_fidelity_receipt import verify_fidelity
    verify_fidelity(f.parents[5],task['model'],task['method'],task['identity']['release_digest'],[task['identity']['host_digest']],d)
    c,r,method=task['concurrency'],task['repeat'],task['method']
    if ids is None:
        spec,panel=_panel(PAPER_DIR,'e6_timing')
        if task['panel_digest']!=spec['panel_digest']:raise ValueError('wrong frozen E6 panel digest')
        ids=[q['question_id'] for q in panel]
    if c not in (1,8) or method not in METHODS or r not in REPEATS or task['seed']!=seed_for_repeat(r):
        raise ValueError('invalid E6 task')
    def payload(suffix):
        matches=[k for k in d['files'] if k.endswith('/'+suffix+'.json')]
        if len(matches)!=1:raise ValueError('missing or ambiguous E6 payload')
        return _read(f.parent/matches[0])
    rows=payload('answers')
    timing=payload('timing')
    warm=payload('warmup')
    prefill=payload('prefill')
    from .profiles import PAPER_MODELS
    if (prefill['engine']!='online' or prefill['model_key']!=task['model'] or prefill['revision']!=PAPER_MODELS[task['model']]['revision']
            or prefill['schema']!='paper-engine-prefill-v1' or prefill['host_digest']!=task['identity']['host_digest']
            or prefill['engine_instance']!=timing['engine_instance'] or prefill['batch_checked']!=(c>=2)):
        raise ValueError('wrong E6 prefill receipt')
    from .paper_prefill_receipt import verify_receipt
    verify_receipt(prefill,model=task['model'],host=task['identity']['host_digest'],instance=timing['engine_instance'],
                   kind='online',concurrency=c,host_revision=PAPER_MODELS[task['model']]['revision'])
    root=f.parents[5]
    links=_prefill_link(root,task['identity']['host_digest'],timing['engine_instance'])
    if d['engine_file_sha256']!=links or prefill!=_read(root/next(iter(links))):
        raise ValueError('wrong E6 engine prefill snapshot')
    expected_preparation=dict(method=method,actor_preloaded=method=='ETCRC')
    if method in ('DEER','CGRS'):
        from .profiles import ROOT
        path='vendor/upstream/DEER/vllm-deer-qwen3.py' if method=='DEER' else 'vendor/upstream_patched/cgrs/crgs.py'
        expected_preparation.update(author_source=path,author_sha256=_filehash(ROOT/path),author_precompiled=True)
    if (timing!=d['summary'] or timing['arrival_order']!=ids or
            [e['question_id'] for e in sorted(rows,key=lambda e:e['started_ns'])]!=ids or
            any((e['method'],e['repeat'],e['stage'])!=(method,r,'E6') for e in rows)
            or timing['prepared']!=expected_preparation
            or timing['method_order']!=list(method_order(r)) or timing['position_in_method_order']!=method_order(r).index(method)+1
            or timing['cache_at_start']!='reset after drained synthetic warmup'
            or warm['seconds']!=timing['warmup_seconds']
            or (warm['output']['method'],warm['output']['stage'],warm['output']['repeat'])!=(method,'E6',r)
            or warm['output']['question_id']!='synthetic-e6-warmup'):
        raise ValueError('invalid E6 timing provenance')
    if (any(e['engine_instance']!=prefill['engine_instance'] for e in rows+[warm['output']])
            or d['execution']['host_digest']!=prefill['host_digest'] or d['execution']['concurrency']!=c
            or not d['execution']['command']):
        raise ValueError('inconsistent timing execution provenance')
    raw=_timing_summary(rows,c)
    memory=timing['memory']
    samples=memory['process_samples']
    devices=set(memory['peak_used_MiB_by_device'])
    if len(samples)!=memory['samples'] or (samples and not devices):
        raise ValueError('inconsistent GPU sample inventory')
    # A failed optional probe can leave either boundary (or all samples) missing.
    if not memory['error'] and (len(samples)<2 or _valid_utc_window(timing) and
            (samples[0]['utc_ns']>timing['utc_begin_ns'] or samples[-1]['utc_ns']<timing['utc_end_ns'])):
        raise ValueError('GPU process sampling does not span timing block')
    if devices and 'gpu' in task['hardware'] and devices!={line.split(',')[0].strip() for line in task['hardware']['gpu'].splitlines()}:
        raise ValueError('timing monitor sampled different devices')
    for sample in samples:
        records=sample['processes']
        observed=all(p['owned'] is True for p in records) and {p['gpu'] for p in records}==devices
        if sample['exclusive']!=observed:raise ValueError('inconsistent process ownership')
    exclusive=not memory['error'] and all(s['exclusive'] for s in samples)
    if exclusive!=memory['exclusive']:raise ValueError('inconsistent GPU process evidence')
    raw['comparable'] &= exclusive
    if raw['actual_peak_concurrency']>c or len(rows)!=50 or len({e['question_id'] for e in rows})!=50 or any(d['summary'][k]!=v for k,v in raw.items()):
        raise ValueError('invalid timed raw records')
    return rows


def _valid_utc_window(row):
    start,end=row.get('utc_begin_ns'),row.get('utc_end_ns')
    return type(start) is int and type(end) is int and 0<start<end


def _timing_means(blocks):
    """Verify the measured chronology of each rotation before pooling its blocks."""
    rotations={}
    groups={}
    metrics=('latency_median_seconds','latency_p95_seconds','questions_per_hour','generated_tokens_per_second')
    for row in blocks:
        rotations.setdefault((row['model'],row['concurrency'],row['repeat']),{})[row['method']]=row
    for (model,c,r),methods in rotations.items():
        order=method_order(r)
        reason=None
        if set(methods)!=set(order):
            reason='incomplete method rotation'
        elif any(not _valid_utc_window(row) for row in methods.values()):
            reason='invalid UTC timing window'
        elif any(methods[a]['utc_end_ns']>methods[b]['utc_begin_ns'] for a,b in zip(order,order[1:])):
            reason='UTC timing windows overlap or methods ran out of rotation order'
        for method,row in methods.items():
            row['block_comparable']=row['comparable']
            row['rotation_exception']=reason
            row['comparable']=row['block_comparable'] and reason is None
            if row['comparable']:
                groups.setdefault((model,method,c),[]).append(row)
    return [dict(model=m,method=met,concurrency=c,rounds=N_REPEATS,
                 **{k:sum(row[k] for row in records)/N_REPEATS for k in metrics})
            for (m,met,c),records in groups.items() if len(records)==N_REPEATS]


def build_audit_reports(root,*,campaign=None,lock=None,checkpoints=None,evaluation_rows=(),conflicts=None):
    """Rebuild completed E5/E6 cells from immutable outputs; leave missing blocks explicit."""
    root=Path(root)
    from .profiles import PAPER_DIR
    if conflicts is None:conflicts=[c for f in (root/'conflicts').glob('*.json') for c in _read(f)['conflicts']]
    campaign=campaign or root.name
    if lock is None and (root/'release/lock.json').is_file():
        from .paper_store import contract,matrix_path,resolve_config,release
        from .paper_campaign import panels,controller,selected
        from .paper_reports import _verify_shard_hosts
        from .profiles import ROOT
        from .paper_store import lock as import_lock
        from .paper_transfer import _recover
        with import_lock(root/'.import.lock'):
            _recover(root)
            lock=release(root)
            _,valid,evaluation_rows=panels(ROOT/'data',contract())
            conflicts=[c for f in (root/'conflicts').glob('*.json') for c in _read(f)['conflicts']]
            checkpoints={}
            for model in ('qwen3-8b','qwen3-32b','deepseek-r1-distill-llama-8b'):
                row=resolve_config(model,'tree')
                cd=controller(root,row)
                if has_conflict(root,[cd,matrix_path(root,row['train_archive']),root/'release/lock.json'],conflicts):continue
                try:
                    winner=selected(root,row,lock,campaign,valid)
                    for rel in _read(cd/'fit/selected.json')['validation_seals']:_verify_shard_hosts(root,_read(root/rel),conflicts)
                    checkpoints[model]=(cd/'fit'/winner['file'],winner['sha256'])
                except (KeyError,ValueError,OSError,TypeError,RuntimeError):
                    continue  # A verified winner is mandatory. The auxiliary report records the gap.
            return build_audit_reports(root,campaign=campaign,lock=lock,checkpoints=checkpoints,
                                       evaluation_rows=evaluation_rows,conflicts=conflicts)
    checkpoints=checkpoints or {}
    reports={}
    for kind,models in [('E5',('qwen3-8b','deepseek-r1-distill-llama-8b')),('E6',('qwen3-8b','qwen3-32b'))]:
        output=root/'reports'/kind
        output.mkdir(parents=True,exist_ok=True)
        refs=[]
        def ref(p):
            refs.append(dict(path=str(p.relative_to(root)),sha256=_filehash(p)))
            return _read(p)
        hosts={}
        def verify_host(digest,model,hw=None):
            from .profiles import PAPER_MODELS
            if not isinstance(digest,str) or len(digest)!=64 or any(k not in '0123456789abcdef' for k in digest):
                raise ValueError('invalid host snapshot digest')
            hostpath=root/'release/hosts'/digest/'environment.json'
            if has_conflict(root,[hostpath],conflicts):raise ValueError('unresolved host dependency conflict')
            if digest not in hosts:hosts[digest]=ref(hostpath)
            host=hosts[digest]
            if (_hash(host)!=digest or host['model']!=model or host['revision']!=PAPER_MODELS[model]['revision']
                    or host['release']!=lock or hw is not None and hw!=host['environment']):
                raise ValueError('wrong host snapshot')
        checked_engines={}
        def verify_engine(record,model,kind):
            execution=record['execution']
            host=execution['host_digest']
            verify_host(host,model)
            uid=record['summary']['engine_instance'] if kind=='online' else execution['engine_instance']
            if not isinstance(uid,str) or len(uid)!=32 or any(k not in '0123456789abcdef' for k in uid):
                raise ValueError('invalid engine instance')
            key=(host,uid)
            f=root/'release/hosts'/host/'prefill'/(uid+'.json')
            if has_conflict(root,[f],conflicts):raise ValueError('unresolved engine prefill conflict')
            if key not in checked_engines:checked_engines[key]=ref(f),_prefill_link(root,host,uid)
            pre,links=checked_engines[key]
            if record['engines']!=[[host,uid]] or record['engine_file_sha256']!=links:
                raise ValueError('changed prefill evidence')
            from .paper_prefill_receipt import verify_receipt
            verify_receipt(pre,model=model,host=host,instance=uid,kind=kind,concurrency=execution['concurrency'],
                           host_revision=hosts[host]['revision'])
            if (pre['model_key'],pre['engine'],pre['host_digest'],pre['engine_instance'])!=(model,kind,host,uid):
                raise ValueError('invalid engine prefill identity')
            return pre
        complete=[]
        missing=[]
        unestimable=[]
        if kind=='E5':
            for model in models:
                base=root/'E5_score'/model
                (output/(model+'.svg')).unlink(missing_ok=True)
                try:
                    selected=base/'panel/selected.json'
                    if not selected.exists():
                        missing.append(dict(model=model,reason='panel missing'));continue
                    if has_conflict(root,[base,root/'release/lock.json'],conflicts):raise ValueError('unresolved delivery conflict')
                    if model not in checkpoints:raise ValueError('missing verified main controller')
                    ckfile,ckhash=checkpoints[model]
                    identity=ref(base/'panel/identity.json')
                    if any(identity[k]!=v for k,v in dict(campaign=campaign,release_digest=lock,model_key=model,
                            profile='collect_natural_b16384',checkpoint_sha256=ckhash).items()):
                        raise ValueError('wrong E5 identity')
                    from .policy import Actor
                    scorer=_NaturalE5(None,base,{},Actor(ckfile),None)
                    points=_verified_points(base,model,identity,ref(selected),ref,scorer,lambda e:verify_engine(e,model,'natural'))
                    if not points:
                        unestimable.append(dict(model=model,reason='zero eligible prefixes after complete scan',scanned=500,prefixes=0));continue
                    frozen_qs={q['question_id']:q for q in _read(base/'panel/pool.json')}
                    pairs=[]
                    for p in points:
                        ck=p['checkpoint_key']
                        for r in REPEATS:
                            seal=base/'paired'/f'r{r:02d}'/ck/'COMPLETE.json'
                            if not seal.exists():
                                missing.append(dict(model=model,repeat=r,checkpoint=ck,reason='pair missing'));continue
                            pair=ref(seal)
                            if pair['checkpoint_key']!=ck or pair['repeat']!=r:raise ValueError('wrong pair seal')
                            for a in ('A','S'):
                                f=seal.parent/a/'answer.json'
                                g=seal.parent/a/'grade.json'
                                ans=ref(f);grade=ref(g)
                                verify_engine(ans,model,'natural')
                                replay=ans['replay']
                                acted=p['candidate'] if a=='A' else p['alternative']
                                follow=ans.get('continuation',{}).get('token_ids',[])
                                if (ans['prompt_token_ids']!=p['prompt_token_ids'] or ans['requested_action']!=a or
                                        ans['action_token']!=acted or ans['output_ids']!=p['prefix_ids']+[acted]+follow or
                                        replay['token_ids']!=[p['candidate']] or len(replay['events'])!=1 or
                                        replay['events'][0]['step']!=p['step'] or replay['events'][0]['candidate_token_id']!=p['candidate']
                                        or replay['events'][0]['observation']['logit_features']['suppression_alternative_id']!=p['alternative']
                                        or grade['reference']!=frozen_qs[p['question_id']]['reference']):
                                    raise ValueError('E5 replay, paired action or reference mismatch')
                                if (_filehash(g)!=pair['files'][a+'/grade.json'] or _filehash(f)!=grade['answer_sha256']
                                        or _filehash(f)!=pair['files'][a+'/answer.json'] or ans['repeat']!=r
                                        or ans['checkpoint_key']!=ck or ans['arm']!=a or ans['p_S']!=p['p_S']
                                        or ans['identity']!=identity or ans['question_id']!=p['question_id'] or ans['seed']!=seed_for_repeat(r)
                                        or grade['grader_release']!=lock or grade['correct'] not in (0,1)
                                        or ans['output_ids'][:p['step']+1]!=p['prefix_ids']+[p['candidate'] if a=='A' else p['alternative']]
                                        or len(ans['output_ids'])!=ans['G_main'] or grade['correct']!=pair[a+'_correct'] or ans['G_main']!=pair[a+'_tokens']):
                                    raise ValueError('E5 graded arm hash or content changed')
                            pairs.append(pair)
                    if len(pairs)==N_REPEATS*len(points):
                        summary=summarize_e5(points,pairs)
                        complete.append(dict(model=model,**summary))
                        fig=output/(model+'.svg')
                        fig.write_text(_score_svg(model,summary),encoding='utf-8')
                except (ValueError,TypeError,KeyError,OSError,RuntimeError,IndexError) as exc:
                    missing.append(dict(model=model,reason=str(exc)))
        else:
            for model in models:
                for method in METHODS:
                    for c in (1,8):
                        for r in REPEATS:
                            where=dict(model=model,method=method,concurrency=c,repeat=r)
                            f=root/'E6_runtime'/model/method/f'c{c:02d}'/f'r{r:02d}'/'COMPLETE.json'
                            if not f.exists():
                                missing.append(where);continue
                            try:
                                base=root/'E6_runtime'/model
                                if has_conflict(root,[f.parent,base/'hardware.json',root/'release/lock.json'],conflicts):raise ValueError('unresolved delivery conflict')
                                panel=load_e6_panel(PAPER_DIR,evaluation_rows)
                                ids=[q['question_id'] for q in panel]
                                d=ref(f);task=d['task']
                                if any(task[k]!=v for k,v in where.items()) or task['seed']!=seed_for_repeat(r):
                                    raise ValueError('wrong timing block')
                                if method=='ETCRC' and model not in checkpoints:raise ValueError('missing verified main controller')
                                ident=dict(campaign=campaign,release_digest=lock,checkpoint_sha256=checkpoints[model][1] if method=='ETCRC' else None)
                                verify_host(task['identity']['host_digest'],model,task['hardware'])
                                if any(task['identity'][k]!=v for k,v in ident.items()) or task['panel_digest']!=_hash(panel):raise ValueError('wrong E6 panel or checkpoint identity')
                                if task['hardware']!=ref(base/'hardware.json'):
                                    raise ValueError('incompatible timing hardware')
                                for rel,h in d['files'].items():
                                    member=f.parent/rel
                                    if member.resolve().is_relative_to(f.parent.resolve()) is False or _filehash(member)!=h:
                                        raise ValueError('timing payload has changed')
                                    refs.append(dict(path=str(member.relative_to(root)),sha256=h))
                                if has_conflict(root,[root/rel for rel in d.get('fidelity_file_sha256',{})],conflicts):
                                    raise ValueError('unresolved fidelity dependency conflict')
                                verify_timing_payload(f,d,ids)
                                refs.extend(dict(path=rel,sha256=h) for rel,h in d.get('fidelity_file_sha256',{}).items())
                                verify_engine(d,model,'online')
                                complete.append(dict(where,**d['summary'],hardware=task['hardware']))
                            except (ValueError,KeyError,TypeError,OSError,StopIteration,IndexError) as exc:
                                missing.append(dict(where,reason=str(exc)))
            _save(output/'three_round_means.json',_timing_means(complete))
        _save(output/'summary.json',dict(complete=complete,missing=missing,unestimable=unestimable,command='runner.paper_audits.build_audit_reports(campaign_root)'))
        (output/'refs.jsonl').write_text(''.join(_json(r)+'\n' for r in refs),encoding='utf-8')
        reports[kind]=dict(complete=len(complete),missing=len(missing),unestimable=len(unestimable))
    return reports

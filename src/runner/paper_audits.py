"""Frozen E5 single-action intervention and E6 end-to-end timing workflows."""
from contextlib import contextmanager, ExitStack
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import threading
import time
import unicodedata
import uuid

from .cli import locked

SEEDS = (2026103005, 2026103006, 2026103007, 2026103008)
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
        path = self.base/hidden['file']
        if 'sha256' in hidden and _filehash(path) != hidden['sha256']:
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
    expected = {(p['checkpoint_key'],r) for p in points for r in range(1,5)}
    actual = {(p['checkpoint_key'],p['repeat']) for p in pairs}
    if actual!=expected or len(pairs)!=len(expected):
        raise ValueError('E5 requires four independent pairs per frozen prefix')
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


def run_e5(root, model, pool, backend, *, grade, repeat_seeds, identity):
    if model not in ('qwen3-8b','deepseek-r1-distill-llama-8b') or tuple(repeat_seeds)!=SEEDS:
        raise ValueError('invalid E5 model or seeds')
    pool=list(pool)
    if len(pool)!=500 or [q['pool_order'] for q in pool]!=list(range(1,501)) or len({q['question_id'] for q in pool})!=500:
        raise ValueError('expected frozen pool in global order')
    base = Path(root)/'E5_score'/model
    panel=base/'panel'
    panel.mkdir(parents=True,exist_ok=True)
    identity=dict(identity,pool_digest=_hash(pool),profile='collect_natural_b16384',model_key=model)
    with locked(base/'.run.lock'):
        bind = panel/'identity.json'
        if bind.exists() and _read(bind)!=identity:
            raise ValueError('E5 identity changed')
        _save(bind,identity)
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
                            _save(fn(q),dict(question_id=q['question_id'],pool_order=q['pool_order'],point=point,trunk=trunk))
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
        for repeat,seed in enumerate(repeat_seeds,1):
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
                                _save(f,dict(results[a],arm=a,repeat=repeat,seed=seed,checkpoint_key=key,p_S=p['p_S'],identity=identity))
                        for a,f in zip(('A','S'),files):
                            r=_read(f)
                            if (r['checkpoint_key'],r['repeat'],r['arm'],r['identity'])!=(key,repeat,a,identity):
                                raise ValueError('paired answer identity mismatch')
                            g=grade(q,r)
                            if g.get('question_id',q['question_id'])!=q['question_id']:raise ValueError('E5 grade linked to wrong question')
                            g=dict(g,reference=q.get('reference'),grader_release=identity.get('release_digest'))
                            c=g.get('correct',g.get('score',g.get('accuracy')))
                            _save(f.parent/'grade.json',dict(g,answer_sha256=_filehash(f)))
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
    if repeat not in range(1,5):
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
        self.n+=1

    def poll(self):
        while not self.done.wait(.2):
            try:
                self.sample()
            except Exception as exc:
                self.error=repr(exc)
                return

    def __enter__(self):
        self.sample()
        self.thread=threading.Thread(target=self.poll,daemon=True)
        self.thread.start()
        return self

    def __exit__(self,*args):
        self.done.set()
        self.thread.join()
        self.sample()

    def report(self):
        return dict(peak_used_MiB_by_device=self.peak,samples=self.n,error=self.error,
                    source='nvidia-smi device memory.used sampled every 0.2s plus command time')


def _timing_summary(rows,concurrency):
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
    if seed!=SEEDS[repeat-1]:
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
        task=dict(identity=identity,model=model,method=method,repeat=repeat,seed=seed,
                  panel_digest=_hash(panel),concurrency=concurrency,hardware=hardware)
        seal=dest/'COMPLETE.json'
        if seal.exists():
            prior=_read(seal)
            if prior['task']!=task or any(_filehash(dest/p)!=h for p,h in prior['files'].items()):
                raise ValueError('E6 sealed timing block mismatch')
            return prior
        attempt=dest/'attempts'/uuid.uuid4().hex
        attempt.mkdir(parents=True)
        rows=[]
        setup_start=time.perf_counter_ns()
        try:
            with backend.session(seed,concurrency) as engine:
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
                result.update(memory=monitor.report(),cache_at_start='reset after drained synthetic warmup',init_seconds=init_s,
                              warmup_seconds=warm_s,utc_begin_ns=utc_begin,utc_end_ns=utc_end,method_order=order,
                              position_in_method_order=order.index(method)+1,arrival_order=ids)
                if result['actual_peak_concurrency']>concurrency:
                    raise ValueError('backend exceeded requested in-flight questions')
                if not result['comparable']:
                    result['load_exception']='measured active question count below requested concurrency'
                _save(attempt/'answers.json',rows)
                _save(attempt/'timing.json',result)
                files={str(f.relative_to(dest)):_filehash(f) for f in sorted(attempt.glob('*.json'))}
                record=dict(task=task,files=files,summary=result)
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


def build_audit_reports(root):
    """Rebuild completed E5/E6 cells from immutable outputs; leave missing blocks explicit."""
    root=Path(root)
    reports={}
    for kind,models in [('E5',('qwen3-8b','deepseek-r1-distill-llama-8b')),('E6',('qwen3-8b','qwen3-32b'))]:
        output=root/'reports'/kind
        output.mkdir(parents=True,exist_ok=True)
        refs=[]
        def ref(p):
            refs.append(dict(path=str(p.relative_to(root)),sha256=_filehash(p)))
            return _read(p)
        complete=[]
        missing=[]
        if kind=='E5':
            for model in models:
                base=root/'E5_score'/model
                selected=base/'panel/selected.json'
                if not selected.exists():
                    missing.append(dict(model=model,reason='panel missing'));continue
                points=ref(selected)['points']
                pairs=[]
                for p in points:
                    ck=p['checkpoint_key']
                    for r in range(1,5):
                        seal=base/'paired'/f'r{r:02d}'/ck/'COMPLETE.json'
                        if not seal.exists():
                            missing.append(dict(model=model,repeat=r,checkpoint=ck,reason='pair missing'));continue
                        pair=ref(seal)
                        if pair['checkpoint_key']!=ck or pair['repeat']!=r:raise ValueError('wrong pair seal')
                        for a in ('A','S'):
                            f=seal.parent/a/'answer.json'
                            g=seal.parent/a/'grade.json'
                            ans=ref(f);grade=ref(g)
                            if (_filehash(g)!=pair['files'][a+'/grade.json'] or _filehash(f)!=grade['answer_sha256']
                                    or _filehash(f)!=pair['files'][a+'/answer.json'] or ans['repeat']!=r
                                    or ans['checkpoint_key']!=ck or ans['arm']!=a or ans['p_S']!=p['p_S']
                                    or grade['correct']!=pair[a+'_correct'] or ans['G_main']!=pair[a+'_tokens']):
                                raise ValueError('E5 graded arm hash or content changed')
                        pairs.append(pair)
                if len(pairs)==4*len(points):
                    summary=summarize_e5(points,pairs)
                    complete.append(dict(model=model,**summary))
                    fig=output/(model+'.svg')
                    fig.write_text(_score_svg(model,summary),encoding='utf-8')
        else:
            groups={}
            model_hardware={}
            for model in models:
                for method in METHODS:
                    for c in (1,8):
                        for r in range(1,5):
                            where=dict(model=model,method=method,concurrency=c,repeat=r)
                            f=root/'E6_runtime'/model/method/f'c{c:02d}'/f'r{r:02d}'/'COMPLETE.json'
                            if not f.exists():
                                missing.append(where);continue
                            d=ref(f);task=d['task']
                            if any(task[k]!=v for k,v in where.items()) or task['seed']!=SEEDS[r-1]:
                                raise ValueError('wrong timing block')
                            if model_hardware.setdefault(model,task['hardware'])!=task['hardware']:
                                raise ValueError('incompatible timing hardware')
                            for rel,h in d['files'].items():
                                member=f.parent/rel
                                if member.resolve().is_relative_to(f.parent.resolve()) is False or _filehash(member)!=h:
                                    raise ValueError('timing payload has changed')
                                refs.append(dict(path=str(member.relative_to(root)),sha256=h))
                            rows=_read(f.parent/next(k for k in d['files'] if k.endswith('/answers.json')))
                            raw=_timing_summary(rows,c)
                            if len(rows)!=50 or len({e['question_id'] for e in rows})!=50 or any(d['summary'][k]!=v for k,v in raw.items()):
                                raise ValueError('invalid timed raw records')
                            complete.append(dict(where,**d['summary'],hardware=task['hardware']))
                            groups.setdefault((model,method,c),[]).append(d['summary'])
            aggregated=[dict(model=m,method=met,concurrency=c,rounds=4,
                             **{k:sum(row[k] for row in records)/4 for k in ('latency_median_seconds','latency_p95_seconds','questions_per_hour','generated_tokens_per_second')})
                        for (m,met,c),records in groups.items() if len(records)==4 and all(row['comparable'] for row in records)]
            _save(output/'four_round_means.json',aggregated)
        _save(output/'summary.json',dict(complete=complete,missing=missing,command='runner.paper_audits.build_audit_reports(campaign_root)'))
        (output/'refs.jsonl').write_text(''.join(_json(r)+'\n' for r in refs),encoding='utf-8')
        reports[kind]=dict(complete=len(complete),missing=len(missing))
    return reports

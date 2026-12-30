"""Immutable run inputs and science-keyed per-question receipts for the paper protocol."""
from __future__ import annotations

from contextlib import contextmanager
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

from treecore.tree_pilot import PAPER_DEN
from .paper_repeats import REPEATS, SEEDS
from .profiles import PAPER_DIR, PAPER_MODELS, ROOT


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def file_hash(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def csv_rows(name):
    with (PAPER_DIR/name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def json_rows(path):
    with Path(path).open('rb') as f:
        return [json.loads(line) for line in f if line.strip()]


def atomic(path, data):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=path.parent,prefix='.'+path.name+'.')
    try:
        with os.fdopen(fd,'wb') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def put(path,value):
    atomic(path,canonical(value)+b'\n')


def put_rows(path,rows):
    atomic(path,b''.join(canonical(v)+b'\n' for v in rows))


@contextmanager
def lock(path, *, blocking=True):
    p=Path(path)
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        yield


def once(path,value):
    with lock(str(path)+'.lock'):
        if Path(path).exists():
            if read(path)!=value: raise ValueError(f'Existing immutable identity differs: {path}')
        else: put(path,value)


def safe_id(s):
    if not isinstance(s,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,110}',s):
        raise ValueError(f'Unsafe identifier {s!r}')
    return s


def contract():
    from .paper_grade import GRADER_VERSION
    spec=read(PAPER_DIR/'protocol.json')
    from .paper_transition import check_contract
    check_contract(spec)
    if spec['training']['utility_length_denominator'] != PAPER_DEN:
        raise ValueError('Inconsistent ETCRC utility denominator')
    if (spec['grading']['version'] != GRADER_VERSION or spec['grading']['worker'] != 'runner.paper_grade'
            or spec['grading']['training_dataset'] != 'math'):
        raise ValueError('Inconsistent paper grading policy')
    if (tuple(spec['repeats']['ids']) != REPEATS or tuple(spec['repeats']['engine_seeds']) != SEEDS
            or spec['panels']['e6_timing']['repeats'] != len(REPEATS)
            or tuple(spec['panels']['e6_timing']['repeat_ids']) != REPEATS):
        raise ValueError('Inconsistent paper repeat schedule')
    for path,expected in spec['artifacts'].items():
        if file_hash(PAPER_DIR/path)!=expected: raise ValueError(f'Protocol input changed: {path}')
    for name in ('e5_candidate_pool','e6_timing'):
        panel=spec['panels'][name]
        if file_hash(PAPER_DIR/panel['file'])!=panel['sha256']:raise ValueError('Changed auxiliary panel '+name)
    return spec


def check_host(root,h,release_id,model):
    if not isinstance(h,str) or not re.fullmatch('[0-9a-f]{64}',h):
        raise ValueError('Invalid host digest')
    record=read(Path(root)/'release'/'hosts'/h/'environment.json')
    if digest(record)!=h or record.get('release')!=release_id or record.get('model')!=model:
        raise ValueError('Host record does not match scientific release/model')
    return record



def campaign_root(workspace,campaign):
    return Path(workspace).resolve()/'results'/'paper-v0.2'/safe_id(campaign)


def release(root):
    """Content identity is portable across hosts and includes actual experimental source."""
    spec=contract()
    files=[*sorted((ROOT/'src').rglob('*.py')),*sorted((ROOT/'vendor').rglob('*.py')),
           *sorted((ROOT/'scripts').glob('*.py')),*sorted(p for p in (ROOT/'requirements').rglob('*') if p.is_file()),
           ROOT/'paper.py',ROOT/'setup_paper.sh',*sorted((ROOT/'configs').glob('*.json'))]
    files=[p for p in files if not p.name.endswith('.local.json')]
    # The shipped CPU acceptance fixtures are inputs to validating on-site baseline runs.
    golden=ROOT/'release'/'fidelity'
    for key in PAPER_MODELS:
        for method in ('Vanilla','NoThinking','TALE-EP','DEER','CGRS'):
            files.extend(golden/key/method/n for n in ('record.json','SHA256SUMS'))
    for p in sorted(PAPER_DIR.rglob('*')):
        if p.is_file(): files.append(p)
    sources={str(p.relative_to(ROOT)):file_hash(p) for p in files}
    obj=dict(schema='etcrc-paper-release-v2',source_digest=digest(sources),inputs=sources,protocol_version=spec['schema_version'])
    path=Path(root)/'release'/'lock.json'
    if path.is_file() and (prior:=read(path)) != obj:
        scope = read(ROOT/'release'/'paper-scope.json')
        base, reduced = scope['base_source_digest'], scope['reduced_source_digest']

        def matches(record, allowed):
            if not isinstance(record, dict) or not isinstance(record.get('inputs'), dict):
                return False
            actual = digest(record['inputs'])
            return actual in allowed and record == dict(obj, source_digest=actual, inputs=record['inputs'])

        # A pure panel reduction keeps all retained question slices and IDs unchanged.
        # Bind both code versions exactly, and never rewrite an existing campaign lock.
        four = scope.get('four_benchmarks')
        if (four and obj['source_digest']==four['source_digest']
                and matches(prior, (four['base_source_digest'],))):
            once(path.with_name('four-benchmarks.json'), obj)
            return prior['source_digest']

        if obj['source_digest'] == scope['stream_source_digest'] and matches(prior, (base, reduced)):
            previous = path.with_name('scope.json')
            if previous.exists() and not matches(read(previous), (reduced,)):
                raise ValueError(f'Existing immutable identity differs: {previous}')
            once(path.with_name('stream.json'), obj)
            return prior['source_digest']
    once(path,obj)
    return obj['source_digest']


def matrix_path(root,template):
    prefix='results/paper-v0.2/{campaign_id}/'
    if not template.startswith(prefix) or '..' in Path(template).parts: raise ValueError(template)
    return Path(root)/template[len(prefix):]


def resolve_config(model,method,family='full_hidden',depth=3,*,e4=False):
    alias={'tree':'ETCRC','as':'AlwaysSuppress','random':'RandomSuppress-0.5','vanilla':'Vanilla',
           'tale':'TALE-EP','deer':'DEER','cgrs':'CGRS','nothinking':'NoThinking'}
    meth=alias.get(method,method)
    # E4 fits its own K3 on the same physical archive as its other depths.
    # Bare tree and --depth 3 must still select the original E1 controller.
    depth_study = e4 or (meth=='ETCRC' and depth!=3)
    rows=[r for r in csv_rows('RUN_MATRIX.csv') if r['model_key']==model and r['method']==meth
          and (r['experiment_owner']=='E4')==depth_study
          and (meth!='ETCRC' or (r['feature_family']==family and int(r['train_depth'])==depth))]
    if len(rows)!=1:raise ValueError(f'Configuration not present in paper matrix: {model} {meth} {family} K{depth}')
    return rows[0]


def verify_weights(runtime,model_key,cache):
    """Hash actual safetensor shards once per inode/ctime; cache never transfers as evidence."""
    model=PAPER_MODELS[model_key]; path=Path(runtime['model_path'])
    if runtime['revision']!=model['revision']:raise ValueError('Wrong revision')
    names=model['weight_sha256']
    if set(p.name for p in path.glob('*.safetensors'))!=set(names):raise ValueError('Missing or extra weight shards')
    fp=path/'model.safetensors.index.json'
    if len(names)>1 or fp.is_file():
        expected_map=read(fp)['weight_map']
        if not isinstance(expected_map,dict) or set(expected_map.values())!=set(names):raise ValueError('Invalid weight index')
        tensor_index={}
        for shard in names:
            with (path/shard).open('rb') as f:
                length=int.from_bytes(f.read(8),'little')
                if not 0<length<100_000_000:raise ValueError('Invalid safetensors header')
                fields=set(json.loads(f.read(length)))-{'__metadata__'}
            if fields.intersection(tensor_index):raise ValueError('Duplicate tensor in frozen shards')
            tensor_index.update(dict.fromkeys(fields,shard))
        if tensor_index!=expected_map:raise ValueError('Weight index differs from safetensors headers')
    # Hugging Face snapshot symlinks are intentionally resolved here.
    for name,expected in {**names,**model['metadata_sha256'],'tokenizer.json':model['tokenizer_sha256']}.items():
        p=path/name; st=p.stat()
        key=digest([expected,st.st_dev,st.st_ino,st.st_size,st.st_ctime_ns])
        receipt=Path(cache)/key
        with lock(str(receipt)+'.lock'):
            if receipt.exists() and read(receipt)==expected:continue
            if file_hash(p)!=expected:raise ValueError(f'Model file does not match frozen revision: {p}')
            put(receipt,expected)


def select_candidate(candidates,graded,expected_qids,epochs=(40,160,600)):
    """Require exactly the Cartesian product of validation questions and the frozen runs."""
    if len(candidates)!=len(epochs) or {int(c['epoch']) for c in candidates}!=set(epochs):raise ValueError('Candidate epochs')
    ids=set(expected_qids);expected={(q,r) for q in ids for r in REPEATS}
    if len(ids)!=len(expected_qids) or not ids:raise ValueError('Duplicate or empty validation panel')
    scores=[]
    for c in candidates:
        records=graded[int(c['epoch'])];keys=[(r['question_id'],r['repeat']) for r in records]
        if len(keys)!=len(expected) or set(keys)!=expected:raise ValueError('Incomplete or duplicate validation cells')
        if any(r['correct'] not in (0,1) or type(r['total_tokens'])!=int or r['total_tokens']<0 for r in records):
            raise ValueError('Unresolved score or invalid cost')
        right=sum(r['correct'] for r in records);total=sum(r['total_tokens'] for r in records)
        scores.append(dict(epoch=c['epoch'],correct=right,total_tokens=total,count=len(keys),integer_utility=PAPER_DEN*right-total))
    winner=max(scores,key=lambda s:(s['integer_utility'],-s['epoch']))
    return dict(selected_epoch=winner['epoch'],candidate_scores=scores,
                checkpoint=next(c for c in candidates if c['epoch']==winner['epoch']))

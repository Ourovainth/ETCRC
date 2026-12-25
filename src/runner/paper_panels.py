"""Deterministic MATH splits for optimization. No model outputs or answer scores."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import re
import unicodedata

from .paper_store import atomic, canonical, digest, file_hash, json_rows


def stem_key(text):
    """Ignore common math formatting, whitespace, punctuation and appended GPQA choices."""
    text = unicodedata.normalize('NFKC', text).casefold()
    text = re.split(r'\n\s*a[.)]\s+', text, maxsplit=1)[0]
    text = re.sub(r'\\(?:left|right|displaystyle|qquad|quad|,|;|!|:)(?![a-z])', '', text)
    text = re.sub(r'\\[dt]frac\b', r'\\frac', text)
    return digest(re.sub(r'[\s$\\{}.,:;?!]+', '', text))


def split_rows(sources, evaluation, plan):
    """Rank rows by source identity in each labeled level, without replacement."""
    import pyarrow.parquet as pq
    from treecore.evaluation import last_boxed

    blocked = {stem_key(q['question']) for q in evaluation}
    blocked_ids = {q['question_id'] for q in evaluation}
    by_level = defaultdict(list)
    for source in sorted(sources):
        subject = source.name.removesuffix('.train.parquet')
        for index, x in enumerate(pq.read_table(source).to_pylist()):
            level = re.fullmatch(r'Level ([1-5])', x['level'] or '')
            ref = last_boxed(x['solution'])
            if not level or not ref or not ref.strip():
                continue
            qid = f'math:train:{subject}:{index}'
            if qid in blocked_ids:
                continue
            question = x['problem']
            group = stem_key(question)
            n = int(level[1])
            by_level[n].append(dict(question_id=qid, group_id=group, reference=ref,
                                    question=question, difficulty_level=n))
    rows = []
    for n in range(1, 6):
        candidates = sorted(by_level[n], key=lambda q: digest([plan['seed'], q['question_id']]))
        pool = iter(candidates)
        for part in ('train', 'validation'):
            for _ in range(plan[part][n-1]):
                q = next((v for v in pool if v['group_id'] not in blocked), None)
                if q is None:
                    raise ValueError(f'Insufficient unique MATH level {n} questions')
                blocked.add(q['group_id'])
                rows.append(dict(q, partition=part))
    return sorted(rows, key=lambda q: digest([plan['seed'], 'order', q['question_id']]))


def check_splits(rows, evaluation, panels):
    plan = panels['sampling']
    if len(rows) != 600 or len({q['question_id'] for q in rows + evaluation}) != len(rows) + len(evaluation):
        raise ValueError('Duplicate question ID or incorrect train/validation size')
    seen = {stem_key(q['question']) for q in evaluation}
    for q in rows:
        group = stem_key(q['question'])
        if group != q['group_id'] or group in seen:
            raise ValueError('Overlapping or inconsistent normalized question: ' + q['question_id'])
        seen.add(group)
    for part in ('train', 'validation'):
        subset = [q for q in rows if q['partition'] == part]
        if Counter(q['difficulty_level'] for q in subset) != Counter(dict(enumerate(plan[part], 1))):
            raise ValueError('Unexpected MATH difficulty counts for ' + part)
        if (digest([q['question_id'] for q in subset]) != panels[part+'_ids_sha256'] or
                digest(subset) != panels[part+'_rows_sha256']):
            raise ValueError('Frozen MATH partition changed: ' + part)


def materialize(data, sources, evaluation, panels, check=False):
    path = Path(data) / panels['collection_file']
    if not path.exists() and not check:
        rows = split_rows(sources, evaluation, panels['sampling'])
        check_splits(rows, evaluation, panels)
        raw = b''.join(canonical(q) + b'\n' for q in rows)
        if hashlib.sha256(raw).hexdigest() != panels['collection_sha256']:
            raise ValueError('Reconstructed MATH panel differs from the release')
        atomic(path, raw)
    if not path.is_file() or file_hash(path) != panels['collection_sha256']:
        raise ValueError(f'Missing or changed paper split {path}. Check the release and data location.')
    check_splits(json_rows(path), evaluation, panels)
    return path

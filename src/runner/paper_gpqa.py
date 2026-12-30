"""Rebuild the paper-only GPQA option panel from locked bytes; never overwrite the old panel."""
from collections import Counter
import csv
import hashlib
import itertools
import json
from pathlib import Path
import re
import unicodedata

from .paper_store import atomic, canonical, file_hash

VERSION = 'gpqa-d-options-v2'
OFFICIAL_SHA = '41d1213cd7a4998605a26c2798500652572007161b3a92817ba46b35befcd305'
LEGACY_SHA = 'ce4ba3b11315fa48d9c5da170daeafed1295755e1f89582059275330b7a9f427'
SUFFIX = r'Please reason step-by-step and put your choice letter without any other text with \boxed{} in the end.'
LETTERS = 'ABCD'


def sha(s):
    return hashlib.sha256(s.encode('utf-8')).hexdigest()


def norm(s):
    # Case and math symbols matter (including L versus l); only fold layout.
    return ' '.join(unicodedata.normalize('NFC', s).split())


def split_prompt(prompt):
    if not prompt.endswith('\n\n' + SUFFIX):
        raise ValueError('Unexpected GPQA prompt suffix')
    out = re.split(r'\n([A-D])\. ', prompt[:-(len(SUFFIX)+2)])
    if out[1::2] != list(LETTERS) or len(set(map(norm,out[2::2]))) != 4:
        raise ValueError('Expected four different labelled options')
    return out[0],out[2::2]


def key(*args):
    return hashlib.sha256(canonical([VERSION,*args])).digest()


def freeze_manifest(legacy, official, timing):
    """Maintainer-only freeze from the pinned official CSV, keeping the DEER question revision."""
    if file_hash(legacy)!=LEGACY_SHA or file_hash(official)!=OFFICIAL_SHA:
        raise ValueError('Wrong upstream bytes')
    old = [q for q in map(json.loads,Path(legacy).read_bytes().splitlines()) if q['dataset']=='gpqa']
    with Path(official).open(encoding='utf-8-sig', newline='') as f: refs=list(csv.DictReader(f))
    with Path(timing).open(encoding='utf-8-sig', newline='') as f:
        timed = {r['question_id'] for r in csv.DictReader(f) if r['dataset']=='GPQA_D'}
    if len(old)!=198 or len(refs)!=198 or len({r['Record ID'] for r in refs})!=198 or len(timed)!=10:
        raise ValueError('GPQA asset cardinality mismatch')
    entries={}
    for i,(q,r) in enumerate(zip(old,refs,strict=True),1):
        qid=q['question_id']; stem,options=split_prompt(q['question'])
        if qid!=f'GPQA-D:DEER:{i}':raise ValueError('DEER/source row association changed')
        code=None
        for pre in ('','Pre-Revision ','Extra Revised '):
            expected=norm(r[pre+'Question'])
            # Verified editorial word replacement by DEER in this single stem.
            if i==104 and r['Record ID']=='recdya6FuYraBU5Rh':
                expected=re.sub(r'\bquestion\b','problem',expected,count=1)
            answers=[norm(r[pre+k]) for k in ('Correct Answer','Incorrect Answer 1','Incorrect Answer 2','Incorrect Answer 3')]
            if expected==norm(stem) and Counter(answers)==Counter(map(norm,options)):
                code=pre or 'Revised';correct=answers[0];break
        if code is None:raise ValueError(f'No verified official question and option multiset for {qid}')
        source_index=list(map(norm,options)).index(correct)
        legacy_reference=q['reference']
        pinned=[j for j,opt in enumerate(options) if re.search(r'\b(?:all|none) of the above\b',opt,re.I)]
        if pinned and pinned!=[3]:raise ValueError('Position-sensitive option needs review')
        entries[qid]=dict(official_id=r['Record ID'],official_form=code.strip(),old_prompt_sha256=sha(q['question']),
                          correct_text_sha256=sha(correct),old_correct_index=source_index,legacy_reference=legacy_reference,keep_last=bool(pinned))
    if not timed<=entries.keys():raise ValueError('Unrecognised timing question')
    for bucket in (timed,entries.keys()-timed):
        ids=sorted(bucket,key=lambda k:(not entries[k]['keep_last'],key('question-order',k)))
        targets=Counter(LETTERS[i%4] for i in range(len(ids)))
        for qid in ids:
            row=entries[qid]
            perms=[p for p in itertools.permutations(range(4)) if (not row['keep_last'] or p[3]==3)
                   and targets[LETTERS[p.index(row['old_correct_index'])]]>0]
            perm=min(perms,key=lambda p:key('permutation',qid,p))
            gold=LETTERS[perm.index(row['old_correct_index'])]
            targets[gold]-=1
            row.update(new_option_order=list(perm),new_reference=gold)
    return dict(version=VERSION,legacy_sha256=LEGACY_SHA,official_csv_sha256=OFFICIAL_SHA,
                official_revision='56686c06f5e19865c153de0fdb11be3890014df7',rows=entries)


def rebuild(legacy_bytes,manifest):
    if hashlib.sha256(legacy_bytes).hexdigest()!=LEGACY_SHA or manifest.get('version')!=VERSION or manifest.get('legacy_sha256')!=LEGACY_SHA or manifest.get('official_csv_sha256')!=OFFICIAL_SHA:
        raise ValueError('Wrong GPQA revision or legacy source')
    seen=set();out=[]
    for line in legacy_bytes.splitlines(keepends=True):
        q=json.loads(line)
        if q['dataset']!='gpqa':
            out.append(line);continue
        qid=q['question_id'];r=manifest['rows'][qid];stem,opts=split_prompt(q['question']);p=r['new_option_order'];g=r['new_reference']
        if (qid in seen or sha(q['question'])!=r['old_prompt_sha256'] or sorted(p)!=list(range(4))
                or r['keep_last'] and p[3]!=3 or g not in list(LETTERS) or p[LETTERS.index(g)]!=r['old_correct_index']
                or sha(norm(opts[p[LETTERS.index(g)]]))!=r['correct_text_sha256']):
            raise ValueError(f'Invalid GPQA source/permutation/reference: {qid}')
        seen.add(qid)
        q.update(question=stem+''.join(f'\n{j}. {opts[i]}' for j,i in zip(LETTERS,p))+'\n\n'+SUFFIX,reference=g)
        out.append((json.dumps(q,ensure_ascii=False)+'\n').encode())
    if seen!=set(manifest['rows']) or len(seen)!=198:raise ValueError('Incomplete GPQA option manifest')
    return b''.join(out)


def retained_rows(path, aliases):
    """Project a locally installed legacy panel without changing any retained bytes."""
    return b''.join(line for line in path.read_bytes().splitlines(keepends=True)
                    if json.loads(line)['dataset'] in aliases)


def verified_panel(raw, paper_dir, panels):
    rev=panels['gpqa_options_revision']
    manifest_path=Path(paper_dir)/rev['manifest']
    if file_hash(manifest_path)!=rev['manifest_sha256']:raise ValueError('GPQA manifest digest mismatch')
    new=rebuild(raw,json.loads(manifest_path.read_bytes()))
    if hashlib.sha256(new).hexdigest()!=panels['evaluation_sha256']:raise ValueError('Unexpected reconstructed GPQA panel')
    return new


def evaluation_rows(data, paper_dir, spec):
    """Also support a read-only upgrade of both pre-existing, independently verified panels."""
    panels=spec['panels']
    rev=panels['gpqa_options_revision']
    path=Path(data)
    if not (path/rev['evaluation_file']).exists() and not (path/rev['legacy_evaluation_file']).exists():
        raw=retained_rows(path/'evaluation.jsonl',spec['dataset_aliases'])
        new=verified_panel(raw,paper_dir,panels)
        if retained_rows(path/'evaluation.gpqa-options-v2.jsonl',spec['dataset_aliases'])!=new:
            raise ValueError('Installed paper evaluation rows differ from the four-benchmark release')
        return list(map(json.loads,new.splitlines()))
    from .paper_store import json_rows
    return json_rows(materialize(path,paper_dir,panels,check=True))


def materialize(data,paper_dir,panels,check=False):
    data=Path(data); rev=panels['gpqa_options_revision']
    path=data/rev['evaluation_file']; old=data/rev['legacy_evaluation_file']
    new=verified_panel(old.read_bytes(),paper_dir,panels)
    if path.exists():
        if path.read_bytes()!=new:raise ValueError(f'Conflicting panel at {path}; preserve for inspection')
    elif check: raise FileNotFoundError(path)
    else: atomic(path,new)
    return path

"""Rebuild publication tables from the unique on-disk generations for each configuration."""
from collections import Counter, defaultdict
import json
from pathlib import Path
from .paper_audits import build_audit_reports
from .paper_campaign import SIZES,blocks,candidates,controller,ident,selected,test_folder
from .paper_cells import check_seal,total
from .paper_store import (contract,csv_rows,file_hash,json_rows,matrix_path,put,put_rows,read,select_candidate)

COSTS=('G_main','G_probe','G_estimate')


def read_round(folder,identity,questions,root):
    counts=Counter()
    refs=[]
    missing=[]
    expected={f's{i:04d}' for i,_ in blocks(questions)}
    extras={f.parent.name for f in (folder/'shards').glob('*/COMPLETE.json')}-expected
    if extras:raise ValueError(f'unexpected sealed shards in {folder}: {extras}')
    for i,sub in blocks(questions):
        loc=folder/'shards'/f's{i:04d}'
        seal_path=loc/'COMPLETE.json'
        if not seal_path.exists():
            missing.append(i);continue
        seal=check_seal(loc,identity)
        ids=[q['question_id'] for q in sub]
        if seal['shard_id']!=i or [q['question_id'] for q in json_rows(loc/'expected_keys.jsonl')]!=ids:
            raise ValueError('wrong shard or frozen question slice')
        answers=json_rows(loc/'answers.jsonl')
        grades=json_rows(loc/'grades.jsonl')
        with (loc/'events.jsonl').open(encoding='utf-8') as f:
            legal=set()
            for line in f:
                e=json.loads(line)
                if e['question_id'] not in ids:raise ValueError('event with unknown question ID')
                if e['kind']!='sr18':continue
                if e['requested_action'] not in ('A','S') or e['actual_action'] not in ('A','S'):
                    raise ValueError('invalid SR18 actions')
                legal.add(e['question_id'])
                counts['legal_events']+=1
                counts['requested_S']+=e['requested_action']=='S'
                counts['actual_S']+=e['actual_action']=='S'
            counts['no_event_questions']+=len(ids)-len(legal)
        actual=defaultdict(Counter)
        with (loc/'calls.jsonl').open(encoding='utf-8') as f:
            for line in f:
                c=json.loads(line)
                if c['question_id'] not in ids or c['role'] not in ('main','probe','estimate'):
                    raise ValueError('invalid call role or question')
                actual[c['question_id']]['G_'+c['role']]+=len(c['output_ids'])
                counts[c['role']+'_calls']+=1
        for a,g in zip(answers,grades,strict=True):
            if (g['repeat']!=identity['repeat'] or a['repeat']!=identity['repeat'] or
                a['stage']!=identity['stage'] or total(a)!=a['total_tokens'] or total(a)!=g['total_tokens'] or
                any(actual[a['question_id']][k]!=a[k] for k in COSTS)):
                raise ValueError('wrong round, stage, or inconsistent token costs')
            counts.update({k:a[k] for k in COSTS})
            counts['questions']+=1
            counts['correct']+=g['correct']
            counts['main_budget_truncations']+=a['termination']=='MAX_NEW_TOKENS'
        refs.append(dict(path=str(seal_path.relative_to(root)),sha256=file_hash(seal_path),files=seal['file_sha256']))
    if missing:return None,refs,dict(missing_shards=missing,sealed_answers=counts['questions'])
    n=counts['questions']
    if n!=len(questions) or not n:raise ValueError('wrong round denominator')
    counts.update({k:0 for k in ('legal_events','requested_S','actual_S','no_event_questions','main_budget_truncations',
                                  'main_calls','probe_calls','estimate_calls')})
    result=dict(counts,accuracy_pct=100*counts['correct']/n,total_tokens_per_question=sum(counts[k] for k in COSTS)/n,
                suppression_rate=counts['actual_S']/counts['legal_events'] if counts['legal_events'] else None,
                truncation_rate=counts['main_budget_truncations']/n)
    return result,refs,None


def summarize_dataset(raw):
    if len(raw)!=4 or {r['repeat'] for r in raw}!={1,2,3,4}:raise ValueError('four distinct rounds required')
    ds={k:sum(r[k] for r in raw)/4 for k in ('accuracy_pct','total_tokens_per_question','truncation_rate')}
    counts={k:sum(r[k] for r in raw) for k in (*COSTS,'questions','correct','legal_events','requested_S','actual_S',
                                                  'no_event_questions','main_budget_truncations','main_calls','probe_calls','estimate_calls')}
    return dict(ds,**counts,**{k+'_per_question':counts[k]/counts['questions'] for k in COSTS},
                suppression_rate=counts['actual_S']/counts['legal_events'] if counts['legal_events'] else None)


def comparisons(cell,baseline,name):
    if baseline is None:
        cell.update({name+'_accuracy_delta_pp':None,name+'_tokens_saved_pct':None})
        return
    base=baseline['total_tokens_per_question']
    cell.update({name+'_accuracy_delta_pp':cell['accuracy_pct']-baseline['accuracy_pct'],
                 name+'_tokens_saved_pct':100*(1-cell['total_tokens_per_question']/base) if base else None})


def macro_average(bydataset):
    if set(bydataset)!=set(SIZES):raise ValueError('five completed datasets required')
    values=list(bydataset.values())
    keys=['accuracy_pct','total_tokens_per_question','truncation_rate',*(k+'_per_question' for k in COSTS)]
    keys+=[k for k in values[0] if k.endswith(('_delta_pp','_saved_pct'))]
    out={k:sum(v[k] for v in values)/5 if all(v.get(k) is not None for v in values) else None for k in keys}
    for k in ('legal_events','actual_S','requested_S','no_event_questions','questions'):
        out[k]=sum(v[k] for v in values)
    out['suppression_rate']=out['actual_S']/out['legal_events'] if out['legal_events'] else None
    return out


def _depth_cost(root,refs):
    base=root/'collection/qwen3-8b/k4'
    def ref(p):refs.append(dict(path=str(p.relative_to(root)),sha256=file_hash(p)))
    costs=[]
    physical=[]
    for p in sorted(base.glob('[0-9][0-9][0-9][0-9]/result.json')):
        ref(p);physical.append((p,read(p)))
    gpu=[]
    for p in sorted((base/'workers').glob('*.json')):
        ref(p);gpu.append(read(p))
    for k in range(1,5):
        rows=[]
        for result_file,proof in physical:
            p=base/f'views/k{k}'/(result_file.parent.name+'.json')
            if file_hash(p)!=proof['views'][f'k{k}']:raise ValueError('depth view digest mismatch')
            ref(p);rows.append(read(p))
        costs.append(dict(depth=k,eligible_questions=sum(bool(r['roots']) for r in rows),
                          roots=sum(len(r['roots']) for r in rows),leaves=sum(len(r['paths']) for r in rows),
                          theoretical_leaves_per_root=2**k,completed_questions=len(rows),
                          logical_remaining_tokens=sum(r['logical_remaining_tokens'] for r in rows),
                          estimated_standalone_new_tokens=sum(r['estimated_standalone_new_tokens'] for r in rows)))
    return dict(shared_physical_archive='collection/qwen3-8b/k4',expected_questions=500,completed_questions=len(physical),
                physical_sampled_tokens=sum(r['cost']['gpu_sampled_tokens'] for _,r in physical),
                recorded_one_gpu_hours=sum(r['one_gpu_hours'] for r in gpu) if gpu else None,
                worker_invocations=len(gpu),views=costs,online_decisions='all eligible events')


def _build(root,campaign,lock,evaluation_rows):
    root=Path(root)
    aliases=contract()['dataset_aliases']
    panel={k:[] for k in SIZES}
    for q in evaluation_rows:panel[aliases[q['dataset']]].append(q)
    if {k:len(v) for k,v in panel.items()}!=SIZES or len({q['question_id'] for ds in panel.values() for q in ds})!=sum(SIZES.values()):
        raise ValueError('invalid frozen evaluation panel')
    matrix=csv_rows('RUN_MATRIX.csv')
    cfgs={}
    dsdata={}
    owners={}
    conf=[]
    for case in (root/'conflicts').glob('*.json'):
        conf.extend(read(case)['conflicts'])
    for row in matrix:
        cfg=row['config_id'];owner=row['experiment_owner'];model=row['model_key']
        owners[model,row['method'],row['feature_family'],row['train_depth']]=cfg
        record=cfgs[cfg]=dict(refs=[],raw=[],missing=[],row=row)
        ck=None
        if row['method']=='ETCRC':
            cd=controller(root,row)
            if not (cd/'fit/selected.json').exists():
                record['missing'].append(dict(reason='missing selected controller'))
                continue
            try:
                winner=selected(cd,lock);ck=winner['sha256']
                for p in (cd/'fit/selected.json',cd/'fit/models.json',cd/'fit'/winner['file']):
                    record['refs'].append(dict(path=str(p.relative_to(root)),sha256=file_hash(p)))
                selection=read(cd/'fit/selected.json')
                recorded=selection['validation_seals']
                graded=defaultdict(list)
                seen=set()
                valid_qids=None
                for c in candidates(cd):
                    for repeat in range(1,5):
                        ids=[]
                        for idx in range(4):
                            loc=cd/'validation'/c['name']/f'r{repeat:02d}'/'shards'/f's{idx:04d}'
                            f=loc/'COMPLETE.json'
                            rel=str(f.relative_to(root))
                            if file_hash(f)!=recorded.get(rel):
                                raise ValueError('missing or changed selected validation evidence')
                            seen.add(rel)
                            seal=check_seal(loc)
                            exp=json_rows(loc/'expected_keys.jsonl')
                            ids.extend(x['question_id'] for x in exp)
                            if (seal['identity']['checkpoint_sha256']!=c['sha256'] or seal['identity']['repeat']!=repeat
                                    or seal['identity']['stage']!='validation' or seal['identity']['campaign']!=campaign
                                    or seal['identity']['release_digest']!=lock or seal['identity']['config_id']!=cfg):
                                raise ValueError('validation provenance mismatch')
                            graded[c['epoch']].extend(json_rows(loc/'grades.jsonl'))
                        if len(ids)!=100 or len(set(ids))!=100 or (valid_qids is not None and valid_qids!=ids):
                            raise ValueError('validation panel mismatch')
                        valid_qids=ids
                replay=select_candidate(candidates(cd),graded,valid_qids)
                if set(recorded)!=seen or any(selection[k]!=v for k,v in replay.items()):
                    raise ValueError('selected winner disagrees with validation replay')
                record['selection']=replay
            except (KeyError,FileNotFoundError,ValueError) as exc:
                record['missing'].append(dict(reason=str(exc)));continue
        for ds,qs in panel.items():
            rounds=[]
            for repeat in range(1,5):
                folder=test_folder(root,row,ds,repeat)
                prefix=str(folder.relative_to(root))+'/'
                if any(x.startswith(prefix) for x in conf):
                    record['missing'].append(dict(dataset=ds,repeat=repeat,reason='unresolved delivery conflict'));continue
                try:
                    r,refs,gap=read_round(folder,ident(lock,campaign,row,owner,ds,repeat,qs,ck),qs,root)
                except (KeyError,ValueError,OSError) as exc:
                    record['missing'].append(dict(dataset=ds,repeat=repeat,reason=str(exc)));continue
                record['refs'].extend(refs)
                if gap:
                    record['missing'].append(dict(dataset=ds,repeat=repeat,**gap));continue
                data=dict(r,dataset=ds,repeat=repeat)
                rounds.append(data);record['raw'].append(data)
            if len(rounds)==4:dsdata[cfg,ds]=summarize_dataset(rounds)
    stages={}
    for stage in ('E1','E2','E3','E4'):
        path=root/'reports'/stage
        path.mkdir(parents=True,exist_ok=True)
        refs=[];raw=[];datasets=[];macros=[];missing=[];selection_rows=[]
        for cfg,record in cfgs.items():
            row=record['row']
            if stage not in row['used_in'].split('|'):continue
            info=dict(config_id=cfg,model_key=row['model_key'],method=row['method'],feature_family=row['feature_family'],
                      train_depth=row['train_depth'],generation_owner=row['experiment_owner'])
            if 'selection' in record:
                selection_rows.append(dict(info,**record['selection']))
            missing+=[dict(info,**d) for d in record['missing']]
            raw+=[dict(info,**d) for d in record['raw']]
            refs+=[dict(config_id=cfg,generation_owner=row['experiment_owner'],**r) for r in record['refs']]
            complete={}
            for ds in SIZES:
                if (cfg,ds) not in dsdata:continue
                cell=dict(dsdata[cfg,ds])
                vanilla=owners.get((row['model_key'],'Vanilla','none',''))
                comparisons(cell,dsdata.get((vanilla,ds)),'vanilla')
                if stage in ('E3','E4'):
                    main=owners.get((row['model_key'],'ETCRC','full_hidden','3'))
                    comparisons(cell,dsdata.get((main,ds)),'full_hidden_k3')
                complete[ds]=cell;datasets.append(dict(info,dataset=ds,**cell))
            if set(complete)==set(SIZES):macros.append(dict(info,**macro_average(complete)))
        if stage=='E4':put(path/'collection_cost.json',_depth_cost(root,refs))
        # Best values are evaluated before rendering; retain all full-precision ties.
        for data,fields in ((macros,('model_key',)),(datasets,('model_key','dataset'))):
            groups=defaultdict(list)
            for r in data:groups[tuple(r[k] for k in fields)].append(r)
            for group in groups.values():
                for r in group:
                    r['best_accuracy_among_complete']=r['accuracy_pct']==max(g['accuracy_pct'] for g in group)
                    r['fewest_tokens_among_complete']=r['total_tokens_per_question']==min(g['total_tokens_per_question'] for g in group)
        for name,rows in [('rounds',raw),('datasets',datasets),('macro',macros),('missing',missing),('refs',refs),('controllers',selection_rows)]:
            put_rows(path/(name+'.jsonl'),rows)
        meta=dict(campaign=campaign,release_digest=lock,macro_cells=len(macros),dataset_cells=len(datasets),
                  complete_rounds=len(raw),gaps=len(missing),accuracy_units='percent',token_units='generated tokens per question',
                  savings='equal-weight average of within-dataset percentages',macro='equal weights across five datasets',
                  command=f'python paper.py report --campaign {campaign}')
        put(path/'summary.json',meta)
        stages[stage]=meta
    return dict(stages=stages,auxiliary=build_audit_reports(root),
                unique_complete_rounds=sum(len(r['raw']) for r in cfgs.values()),
                unique_answers_in_complete_rounds=sum(v['questions'] for r in cfgs.values() for v in r['raw']))


def build(root,campaign,lock,evaluation_rows):
    from .paper_store import lock as campaign_lock
    from .paper_transfer import _recover
    root=Path(root)
    with campaign_lock(root/'.import.lock'):
        _recover(root)
        return _build(root,campaign,lock,evaluation_rows)

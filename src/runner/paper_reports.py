"""Rebuild publication tables from the unique on-disk generations for each configuration."""
from collections import Counter, defaultdict
import json
from pathlib import Path
from treecore.tree_pilot import PAPER_DEN
from .paper_audits import build_audit_reports,has_conflict
from .profiles import PAPER_MODELS
from .paper_campaign import SIZES,blocks,controller,ident,selected,test_folder
from .paper_repeats import REPEATS, N_REPEATS, seed_for_repeat
from .paper_cells import check_seal,total
from .paper_store import (contract,csv_rows,file_hash,json_rows,matrix_path,put,put_rows,read)

COSTS=('G_main','G_probe','G_estimate')


ESTIMATE_COUNTS = ('estimate_parse_successes','estimate_parse_failures','estimate_limit_hits')
ESTIMATE_RATES = ('estimate_parse_success_rate','estimate_parse_failure_rate','estimate_limit_hit_rate')
TRANSITIONS = ('natural','budget','thinking_eos','early_exit')


def _diagnostics(counts, answer):
    reason = answer.get('transition_reason')
    if reason is not None:
        if reason not in TRANSITIONS:
            raise ValueError('Unknown transition reason')
        counts['transition_'+reason] += 1
    if answer.get('method') == 'TALE-EP':
        parsed, hit = answer['estimate_parse_success'], answer['estimate_hit_limit']
        n = answer['G_estimate']
        if (type(parsed) is not bool or type(hit) is not bool or not 0<n<=1024 or
                parsed != (answer['estimated_budget'] >= 0) or (hit and n!=1024)):
            raise ValueError('Inconsistent TALE estimate evidence')
        counts['estimate_parse_successes'] += int(parsed)
        counts['estimate_parse_failures'] += int(not parsed)
        counts['estimate_limit_hits'] += int(hit)


def _rates(counts):
    n = counts['estimate_calls']
    if n:
        if n != counts['questions'] or counts['estimate_parse_successes']+counts['estimate_parse_failures'] != n:
            raise ValueError('Expected one recorded estimate per TALE question')
        return {rate: counts[name]/n for name,rate in zip(ESTIMATE_COUNTS,ESTIMATE_RATES)}
    return {}


def _verify_shard_hosts(root,seal,conflicts):
    # check_seal validates hashes and engine identity. Suppress contested evidence even
    # when the copy currently present on disk is intact.
    paths=[root/'release/hosts'/h/'environment.json' for h in seal['host_digests']]
    paths.extend(root/'release/hosts'/h/'prefill'/(instance+'.json') for h,instance in seal['engines'])
    paths.extend(root/rel for rel in seal.get('fidelity_file_sha256',{}))
    if has_conflict(root,paths,conflicts):raise ValueError('unresolved host or fidelity dependency conflict')


def read_round(folder,identity,questions,root,conflicts=()):
    if identity['engine_seed']!=seed_for_repeat(identity['repeat']):
        raise ValueError('wrong engine seed for round')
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
        seal=check_seal(loc,identity,questions=sub)
        _verify_shard_hosts(root,seal,conflicts)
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
            _diagnostics(counts,a)
            counts['questions']+=1
            counts['correct']+=g['correct']
            counts['main_budget_truncations']+=a['termination']=='MAX_NEW_TOKENS'
        refs.append(dict(path=str(seal_path.relative_to(root)),sha256=file_hash(seal_path),files=seal['file_sha256'],
                         fidelity_file_sha256=seal.get('fidelity_file_sha256',{})))
    if missing:return None,refs,dict(missing_shards=missing,sealed_answers=counts['questions'])
    n=counts['questions']
    if n!=len(questions) or not n:raise ValueError('wrong round denominator')
    counts.update({k:0 for k in ('legal_events','requested_S','actual_S','no_event_questions','main_budget_truncations',
                                  'main_calls','probe_calls','estimate_calls')})
    result=dict(counts,**_rates(counts),accuracy_pct=100*counts['correct']/n,total_tokens_per_question=sum(counts[k] for k in COSTS)/n,
                suppression_rate=counts['actual_S']/counts['legal_events'] if counts['legal_events'] else None,
                truncation_rate=counts['main_budget_truncations']/n)
    result['utility']=result['accuracy_pct']/100-result['total_tokens_per_question']/PAPER_DEN
    return result,refs,None


def summarize_dataset(raw):
    if len(raw)!=N_REPEATS or {r['repeat'] for r in raw}!=set(REPEATS):
        raise ValueError(f'required rounds: {REPEATS}')
    ds={k:sum(r[k] for r in raw)/N_REPEATS for k in ('accuracy_pct','total_tokens_per_question','truncation_rate')}
    ds['utility']=ds['accuracy_pct']/100-ds['total_tokens_per_question']/PAPER_DEN
    counts={k:sum(r[k] for r in raw) for k in (*COSTS,'questions','correct','legal_events','requested_S','actual_S',
                                                  'no_event_questions','main_budget_truncations','main_calls','probe_calls','estimate_calls')}
    for field in (*ESTIMATE_COUNTS, *('transition_'+v for v in TRANSITIONS)):
        if any(field in r for r in raw):
            counts[field]=sum(r.get(field,0) for r in raw)
    return dict(ds,**counts,**_rates(counts),**{k+'_per_question':counts[k]/counts['questions'] for k in COSTS},
                suppression_rate=counts['actual_S']/counts['legal_events'] if counts['legal_events'] else None)


def comparisons(cell,baseline,name):
    if name=='vanilla':
        base=baseline['total_tokens_per_question'] if baseline else None
        cell['compression_rate_pct']=100*cell['total_tokens_per_question']/base if base else None
    if baseline is None:
        cell.update({name+'_accuracy_delta_pp':None,name+'_tokens_saved_pct':None})
        return
    base=baseline['total_tokens_per_question']
    cell.update({name+'_accuracy_delta_pp':cell['accuracy_pct']-baseline['accuracy_pct'],
                 name+'_tokens_saved_pct':100*(1-cell['total_tokens_per_question']/base) if base else None})


def macro_average(bydataset):
    if set(bydataset)!=set(SIZES):raise ValueError('five completed datasets required')
    values=list(bydataset.values())
    keys=['accuracy_pct','total_tokens_per_question','utility','truncation_rate',*(k+'_per_question' for k in COSTS)]
    keys+=[k for k in ESTIMATE_RATES if k in values[0]]
    keys+=[k for k in values[0] if k.endswith(('_delta_pp','_saved_pct')) or k=='compression_rate_pct']
    out={k:sum(v[k] for v in values)/5 if all(v.get(k) is not None for v in values) else None for k in keys}
    for k in ('legal_events','actual_S','requested_S','no_event_questions','questions'):
        out[k]=sum(v[k] for v in values)
    for name in (*ESTIMATE_COUNTS, *('transition_'+v for v in TRANSITIONS)):
        if any(name in v for v in values):
            out[name]=sum(v.get(name,0) for v in values)
    out['suppression_rate']=out['actual_S']/out['legal_events'] if out['legal_events'] else None
    return out


def _depth_cost(root,refs,campaign,lock,collection_cache,conflicts,matrix):
    from .paper_collection_proof import collection_proof
    arms=[r for r in matrix if r['experiment_owner']=='E4']
    archives={(r['model_key'],r['train_archive']) for r in arms}
    if len(archives)!=1:raise ValueError('E4 requires one shared collection archive')
    model,template=archives.pop()
    base=matrix_path(root,template)
    depths=sorted(int(r['train_depth']) for r in arms)
    if depths!=list(range(1,len(arms)+1)) or base.name!=f'k{depths[-1]}':
        raise ValueError('E4 depth rows do not cover the shared archive')
    if has_conflict(root,[base,root/'release/lock.json'],conflicts):
        raise ValueError('unresolved collection conflict')
    def ref(p):refs.append(dict(path=str(p.relative_to(root)),sha256=file_hash(p)))
    costs=[]
    physical=[]
    manifest=read(base/'manifest.json') if (base/'manifest.json').exists() else None
    if manifest and (manifest['model_key'],manifest['depth'])!=(model,depths[-1]):raise ValueError('Wrong E4 collection archive')
    proof=collection_proof(collection_cache,root,base,campaign,lock) if manifest else None
    for p in sorted(base.glob('[0-9][0-9][0-9][0-9]/result.json')):
        receipt=read(p);index=int(p.parent.name)
        if not proof or index>=len(manifest['ids']):raise ValueError('Missing collection manifest or unexpected question')
        ref(p);physical.append((p,receipt))
    gpu=[]
    for p in sorted((base/'workers').glob('*.json')):
        worker=read(p)
        if not proof:raise ValueError('Missing collection worker manifest')
        proof.worker(worker)
        ref(p);gpu.append(worker)
    for k in depths:
        rows=[]
        for result_file,receipt in physical:
            p=base/f'views/k{k}'/(result_file.parent.name+'.json')
            checksum=file_hash(p)
            if checksum!=receipt['views'][f'k{k}']:raise ValueError('depth view digest mismatch')
            shallow=read(p)
            if shallow['depth']!=k:raise ValueError('Wrong E4 depth view')
            index=int(result_file.parent.name)
            proof.compact(manifest['ids'][index],receipt,shallow['producer_sha256'])
            refs.append(dict(path=str(p.relative_to(root)),sha256=checksum));rows.append(shallow)
        costs.append(dict(depth=k,eligible_questions=sum(bool(r['roots']) for r in rows),
                          roots=sum(len(r['roots']) for r in rows),leaves=sum(len(r['paths']) for r in rows),
                          theoretical_leaves_per_root=2**k,completed_questions=len(rows),
                          logical_remaining_tokens=sum(r['logical_remaining_tokens'] for r in rows),
                          estimated_standalone_new_tokens=sum(r['estimated_standalone_new_tokens'] for r in rows)))
    if proof and has_conflict(root,proof.dependencies(),conflicts):
        raise ValueError('unresolved collection host conflict')
    return dict(shared_physical_archive=str(base.relative_to(root)),expected_questions=500,completed_questions=len(physical),
                physical_sampled_tokens=sum(r['cost']['gpu_sampled_tokens'] for _,r in physical),
                recorded_one_gpu_hours=sum(r['one_gpu_hours'] for r in gpu) if gpu else None,
                worker_invocations=len(gpu),views=costs,online_decisions='all eligible events')


def _attempt_gpu_hours(attempts):
    """Count overlapping shard intervals of one decoder once, keeping legacy totals."""
    streams = defaultdict(list)
    hours = 0.
    for a in attempts:
        execution = a['execution']
        tp, stream = execution['tp'], execution.get('stream_id')
        if stream is None:
            hours += a['elapsed_seconds'] * tp / 3600
            continue
        start = a['start_ns']
        end = start + round(a['elapsed_seconds'] * 1e9)
        streams[execution['host_digest'], stream, tp].append((start, end))
    for (_, _, tp), windows in streams.items():
        cursor = 0
        for start, end in sorted(windows):
            hours += max(0, end - max(start, cursor)) * tp / 3.6e12
            cursor = max(cursor, end)
    return hours


def _offline_cost(root,row,cd,selection,proof,conflicts):
    archive=matrix_path(root,row['train_archive'])
    physical=[read(p) for p in archive.glob('[0-9][0-9][0-9][0-9]/result.json')]
    workers=[read(p) for p in (archive/'workers').glob('*.json')]
    for worker in workers:proof.worker(worker)
    if has_conflict(root,proof.dependencies(),conflicts):raise ValueError('unresolved collection host conflict')
    training=read(cd/'fit/training.json')
    attempts=[e for rel in selection['validation_seals'] for e in json_rows(root/Path(rel).parent/'executions.jsonl')]
    roots=[p['cost']['roots'] for p in physical]
    return dict(eligible_questions=sum(n>0 for n in roots),roots=sum(roots),selected_epoch=selection['selected_epoch'],
                model=row['model_key'],shared_physical_archive=str(archive.relative_to(root)),collection_questions=len(physical),
                collection_complete=len(physical)==500,collection_sampled_tokens=sum(p['cost']['gpu_sampled_tokens'] for p in physical) if physical else None,
                collection_worker_receipts=len(workers),
                collection_worker_coverage_questions=len({i for w in workers for i in w['completed_indices']}),
                collection_worker_recorded_tokens=sum(w['gpu_sampled_tokens'] for w in workers) if workers else None,
                collection_worker_gpu_hours=sum(w['one_gpu_hours'] for w in workers) if workers else None,
                fit_wall_seconds=training['elapsed_seconds'],validation_attempts=len(attempts),
                validation_elapsed_is_lower_bound=any(a['elapsed_is_lower_bound'] for a in attempts),
                validation_unresolved_calls=sum(a['unresolved_calls'] for a in attempts),
                validation_token_counts_complete=all(a['exact_finished_call_tokens'] for a in attempts),
                validation_shard_attempt_wall_seconds=sum(a['elapsed_seconds'] for a in attempts),
                validation_observed_attempt_gpu_hours=_attempt_gpu_hours(attempts),
                validation_successful_tokens=sum(s['total_tokens'] for s in selection['candidate_scores']),
                validation_successful_questions=sum(s['count'] for s in selection['candidate_scores']),
                validation_observed_attempt_tokens={k:sum(a['generated_token_counts'][k] for a in attempts) for k in ('main','probe','estimate')},
                timing_note='Shard seconds include initialization and grading. GPU hours count overlapping attempts in each continuous stream once. Legacy shard times and independent streams are additive.')


def verified_controller(root, row, release, campaign, valid, collection_cache, conflicts):
    """Use identical selection and provenance checks in the main and latency reports."""
    cd = controller(root, row)
    archive = matrix_path(root, row['train_archive'])
    if has_conflict(root, [cd, archive, root/'release/lock.json'], conflicts):
        raise ValueError('unresolved controller dependency conflict')
    winner = selected(root, row, release, campaign, valid, collection_cache=collection_cache)
    proof = collection_cache[archive]
    if has_conflict(root, proof.dependencies(), conflicts):
        raise ValueError('unresolved collection host conflict')
    selection = read(cd/'fit/selected.json')
    for rel in selection['validation_seals']:
        _verify_shard_hosts(root, read(root/rel), conflicts)
    return winner, selection, proof


def _build(root,campaign,lock,evaluation_rows,valid=None):
    root=Path(root)
    aliases=contract()['dataset_aliases']
    panel={k:[] for k in SIZES}
    for q in evaluation_rows:panel[aliases[q['dataset']]].append(q)
    if {k:len(v) for k,v in panel.items()}!=SIZES or len({q['question_id'] for ds in panel.values() for q in ds})!=sum(SIZES.values()):
        raise ValueError('invalid frozen evaluation panel')
    matrix=csv_rows('RUN_MATRIX.csv')
    cfgs={}
    collection_cache={}
    dsdata={}
    owners={}
    checkpoints={}
    offline={}
    conf=[]
    for case in (root/'conflicts').glob('*.json'):
        conf.extend(read(case)['conflicts'])
    for row in matrix:
        cfg=row['config_id'];owner=row['experiment_owner'];model=row['model_key']
        owners[owner,model,row['method'],row['feature_family'],row['train_depth']]=cfg
        record=cfgs[cfg]=dict(refs=[],raw=[],missing=[],row=row)
        ck=None
        if row['method']=='ETCRC':
            cd=controller(root,row)
            if not (cd/'fit/selected.json').exists():
                record['missing'].append(dict(reason='missing selected controller'))
                continue
            try:
                winner,selection,archive_proof = verified_controller(
                    root, row, lock, campaign, valid, collection_cache, conf)
                ck=winner['sha256']
                for p in (cd/'fit/selected.json',cd/'fit/models.json',cd/'fit'/winner['file']):
                    record['refs'].append(dict(path=str(p.relative_to(root)),sha256=file_hash(p)))
                record['selection']={k:selection[k] for k in ('selected_epoch','candidate_scores','checkpoint')}
                if owner=='E1' and row['feature_family']=='full_hidden' and row['train_depth']=='3':
                    checkpoints[model]=(cd/'fit'/winner['file'],ck)
                    try:offline[model]=_offline_cost(root,row,cd,selection,archive_proof,conf)
                    except (KeyError,OSError,ValueError) as exc:offline[model]=dict(model=model,reason=str(exc))
            except (KeyError,OSError,ValueError,TypeError,RuntimeError) as exc:
                record['missing'].append(dict(reason=str(exc)));continue
        for ds,qs in panel.items():
            rounds=[]
            for repeat in REPEATS:
                folder=test_folder(root,row,ds,repeat)
                if has_conflict(root,[folder,root/'release/lock.json'],conf):
                    record['missing'].append(dict(dataset=ds,repeat=repeat,reason='unresolved delivery conflict'));continue
                try:
                    r,refs,gap=read_round(folder,ident(lock,campaign,row,owner,ds,repeat,qs,ck),qs,root,conf)
                except (KeyError,ValueError,OSError) as exc:
                    record['missing'].append(dict(dataset=ds,repeat=repeat,reason=str(exc)));continue
                record['refs'].extend(refs)
                if gap:
                    record['missing'].append(dict(dataset=ds,repeat=repeat,**gap));continue
                data=dict(r,dataset=ds,repeat=repeat)
                rounds.append(data);record['raw'].append(data)
            if len(rounds)==N_REPEATS:dsdata[cfg,ds]=summarize_dataset(rounds)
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
                vanilla=owners.get(('E1',row['model_key'],'Vanilla','none',''))
                comparisons(cell,dsdata.get((vanilla,ds)),'vanilla')
                if stage in ('E3','E4'):
                    # Only the E4 K3 controller is fitted to the shared depth-ablation archive.
                    main_owner='E4' if stage=='E4' else 'E1'
                    main=owners.get((main_owner,row['model_key'],'ETCRC','full_hidden','3'))
                    comparisons(cell,dsdata.get((main,ds)),'full_hidden_k3')
                complete[ds]=cell;datasets.append(dict(info,dataset=ds,**cell))
            if set(complete)==set(SIZES):macros.append(dict(info,**macro_average(complete)))
        if stage=='E4':
            try:
                costs=_depth_cost(root,refs,campaign,lock,collection_cache,conf,matrix)
            except (ValueError,KeyError,OSError,TypeError) as exc:costs=dict(reason=str(exc))
            put(path/'collection_cost.json',costs)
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
        meta=dict(campaign=campaign,release_digest=lock,repeat_ids=list(REPEATS),macro_cells=len(macros),dataset_cells=len(datasets),
                  complete_rounds=len(raw),gaps=len(missing),accuracy_units='percent',token_units='generated tokens per question',
                  utility=f'accuracy_pct / 100 - total_tokens_per_question / {PAPER_DEN}',
                  compression_rate_pct='100 * mean tokens / Vanilla mean tokens within each dataset',
                  savings='equal-weight average of within-dataset percentages',macro='equal weights across five datasets',
                  command=f'python paper.py report --campaign {campaign}')
        put(path/'summary.json',meta)
        stages[stage]=meta
    auxiliary=build_audit_reports(root,campaign=campaign,lock=lock,checkpoints=checkpoints,evaluation_rows=evaluation_rows,conflicts=conf)
    put(root/'reports/E6/offline_cost.json',[offline.get(m,dict(model=m,reason='missing verified main controller')) for m in PAPER_MODELS])
    return dict(stages=stages,auxiliary=auxiliary,
                unique_complete_rounds=sum(len(r['raw']) for r in cfgs.values()),
                unique_answers_in_complete_rounds=sum(v['questions'] for r in cfgs.values() for v in r['raw']))


def build(root,campaign,lock,evaluation_rows,*,valid=None):
    from .paper_store import lock as campaign_lock
    from .paper_transfer import _recover
    root=Path(root)
    with campaign_lock(root/'.import.lock'):
        _recover(root)
        return _build(root,campaign,lock,evaluation_rows,valid)

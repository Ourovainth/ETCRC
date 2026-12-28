from runner.paper_grade import GRADER_VERSION
import tempfile
from paper_test_host import fixture_shard
import unittest
from pathlib import Path
from unittest.mock import patch
from runner import paper_reports as reports
from runner.paper_campaign import ident,test_folder as folder
from runner.paper_cells import run_shard
from runner.paper_store import csv_rows,json_rows

class ReportTests(unittest.TestCase):
    def test_validation_time_counts_one_stream_once(self):
        def op(stream, start, seconds):
            return dict(start_ns=start*10**9, elapsed_seconds=seconds,
                        execution=dict(tp=1, stream_id=stream, host_digest='a'))
        rows = [op('s', 5, 10), op('s', 1, 11), op('s', 4, 2), op('s', 20, 4),
                op('other', 5, 3), dict(elapsed_seconds=7, execution=dict(tp=1))]
        self.assertAlmostEqual(reports._attempt_gpu_hours(rows)*3600, 14+4+3+7)

    def test_three_rounds_five_datasets_shared_refs(self):
        sizes={'MATH500':2,'AMC23':1,'AIME24':1,'AIME25':1,'GPQA_D':1}
        alias=dict(zip(('math','amc','aime','aime25','gpqa'),sizes))
        panel=[dict(dataset=d,question_id=f'{d}/{i}') for d,k in alias.items() for i in range(sizes[k])]
        vanilla=next(r for r in csv_rows('RUN_MATRIX.csv') if r['model_key']=='qwen3-4b' and r['method']=='Vanilla')
        suppress=next(r for r in csv_rows('RUN_MATRIX.csv') if r['model_key']=='qwen3-4b' and r['method']=='AlwaysSuppress')
        with tempfile.TemporaryDirectory() as t, patch.object(reports,'SIZES',sizes),patch.object(reports,'csv_rows',return_value=[vanilla,suppress]):
            root=Path(t)
            for row in (vanilla,suppress):
                own=row['experiment_owner']
                for d,ds in alias.items():
                    qs=[q for q in panel if q['dataset']==d]
                    for rep in (1,2,3):
                        key=ident('lock','campaign',row,own,ds,rep,qs)
                        def generate(chosen):
                            for q in chosen:
                                l=10 if d=='math' else 2
                                n=l if row==vanilla else 1
                                yield dict(question_id=q['question_id'],termination='EOS',stage=own,repeat=rep,
                                           visible='OK',G_main=n,G_probe=0,G_estimate=0,
                                           calls=[dict(role='main',ids=[1]*n,output_ids=[1]*n)],events=[dict(kind='sr18',requested_action='S',
                                           actual_action='S' if row==suppress else 'A')])
                        fixture_shard(root,folder(root,row,ds,rep)/'shards/s0000',key,0,qs,generate,
                                  lambda q,a:dict(question_id=q['question_id'],correct=int(d=='math')))
            # A leftover directory from a four-round run must never enter the paper tables.
            import shutil
            source=folder(root,vanilla,'MATH500',3)
            shutil.copytree(source,source.with_name('r04'))
            out=reports.build(root,'campaign','lock',panel)
            e1=json_rows(root/'reports/E1/macro.jsonl')[0]
            self.assertEqual(e1['accuracy_pct'],20)
            self.assertAlmostEqual(e1['total_tokens_per_question'],3.6)
            self.assertAlmostEqual(e1['utility'],.2-3.6/40960)
            for level in ('rounds','datasets'):
                for rec in json_rows(root/f'reports/E1/{level}.jsonl'):
                    self.assertAlmostEqual(rec['utility'],rec['accuracy_pct']/100-rec['total_tokens_per_question']/40960)
            self.assertEqual(out['unique_answers_in_complete_rounds'],36)
            self.assertEqual(out['unique_complete_rounds'],30)
            self.assertEqual(e1['questions'],18)
            self.assertEqual(json_rows(root/'reports/E2/missing.jsonl'),[])
            e2=json_rows(root/'reports/E2/macro.jsonl')[1]
            self.assertEqual(e2['vanilla_tokens_saved_pct'],58)
            self.assertEqual(e1['compression_rate_pct'],100)
            self.assertEqual(e2['compression_rate_pct'],42)
            math = next(x for x in json_rows(root/'reports/E2/datasets.jsonl')
                        if x['method']=='AlwaysSuppress' and x['dataset']=='MATH500')
            self.assertEqual(math['compression_rate_pct'],10)
            cell = dict(total_tokens_per_question=2,accuracy_pct=1)
            reports.comparisons(cell,None,'vanilla')
            self.assertIsNone(cell['compression_rate_pct'])
            self.assertEqual(e2['suppression_rate'],1)
            e1refs=json_rows(root/'reports/E1/refs.jsonl')
            e2refs=json_rows(root/'reports/E2/refs.jsonl')
            self.assertEqual(len(e1refs),15)
            self.assertEqual(len(e2refs),30)
            self.assertFalse(any('/r04/' in r['path'] for r in e2refs))
            self.assertEqual(e1refs,[r for r in e2refs if r['generation_owner']=='E1'])
            from runner.paper_store import put
            put(root/'conflicts/test.json',dict(conflicts=[str((folder(root,suppress,'AIME24',1)/'shards/s0000/grades.jsonl').relative_to(root))]))
            out=reports.build(root,'campaign','lock',panel)
            self.assertEqual(out['stages']['E2']['macro_cells'],1)
            self.assertEqual(out['stages']['E2']['dataset_cells'],9)
            gaps=json_rows(root/'reports/E2/missing.jsonl')
            self.assertEqual([(r['dataset'],r['repeat']) for r in gaps],[('AIME24',1)])

    def test_fourth_round_cannot_replace_a_missing_round(self):
        for repeats in ((1,2,4),(1,2,3,4),(1,2,2)):
            with self.subTest(repeats=repeats),self.assertRaises(ValueError):
                reports.summarize_dataset([dict(repeat=r) for r in repeats])
        with self.assertRaises(ValueError):
            reports.read_round(None,dict(repeat=4,engine_seed=2026103008),[],None)


    def test_conflicted_training_cannot_publish_selected_controller(self):
        import json
        from runner.paper_store import put,matrix_path
        from runner.paper_campaign import controller
        row=next(r for r in csv_rows('RUN_MATRIX.csv') if r['model_key']=='qwen3-8b' and r['method']=='ETCRC' and r['feature_family']=='full_hidden' and r['train_depth']=='3')
        panel=[dict(dataset='math',question_id='q')]
        with tempfile.TemporaryDirectory() as t,patch.object(reports,'csv_rows',return_value=[row]),patch.object(reports,'SIZES',{'MATH500':1}):
            root=Path(t)
            cd=controller(root,row)
            put(cd/'fit/selected.json',{})
            archive=matrix_path(root,row['train_archive'])
            put(root/'conflicts/case.json',dict(conflicts=[str((archive/'manifest.json').relative_to(root))]))
            with patch.object(reports,'selected',side_effect=AssertionError('conflicted selection used')):
                reports.build(root,'campaign','lock',panel)
            missing=json_rows(root/'reports/E1/missing.jsonl')
            self.assertIn('conflict',missing[0]['reason'])
            self.assertEqual(json_rows(root/'reports/E1/controllers.jsonl'),[])
            self.assertIn('reason',json.loads((root/'reports/E6/offline_cost.json').read_text())[0])

    def test_offline_cost_separates_valid_answers_from_interrupted_attempts(self):
        from runner.paper_store import put,put_rows
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);cd=root/'controllers/m/head'
            put(cd/'fit/training.json',{'elapsed_seconds':3.5})
            col=root/'collection/m/k3'
            put(col/'0000/result.json',dict(cost=dict(gpu_sampled_tokens=10,roots=2)))
            from paper_test_host import fixture_collection,fixture_natural_prefill
            from runner.paper_collection_proof import CollectionProof
            from runner.paper_store import file_hash
            from runner.profiles import PAPER_MODELS
            model='qwen3-8b';revision=PAPER_MODELS[model]['revision']
            rt,_=fixture_collection(root,model,revision)
            pre=fixture_natural_prefill(rt,1);uid=pre['engine_instance']
            producer=dict(host_digest=rt['_host_digest'],engine_instance=uid,concurrency=1,
                          prefill_sha256=file_hash(Path(rt['_prefill_dir'])/(uid+'.json')))
            proof=CollectionProof(root,dict(campaign_id='campaign',release_digest='freeze',model_key=model,revision=revision,
                    ids=['q'],utility_length_denominator=40960,grader=GRADER_VERSION,schema='etcrc-paper-v0.2-tree',profile_id='collect_ratio06_b16384',budget=16384,think_ratio=.6,force_think_close=True),'campaign','freeze')
            put(col/'workers/run.json',dict(version=proof.version,producer=producer,one_gpu_hours=.05,completed_indices=[0],gpu_sampled_tokens=12))
            rel='controllers/m/head/validation/e40/r01/shards/s0000/COMPLETE.json'
            ops=[dict(elapsed_seconds=10,unresolved_calls=1,elapsed_is_lower_bound=True,exact_finished_call_tokens=False,
                      execution=dict(tp=1),generated_token_counts=dict(main=3,probe=1,estimate=0)),
                 dict(elapsed_seconds=20,unresolved_calls=0,elapsed_is_lower_bound=False,exact_finished_call_tokens=True,
                      execution=dict(tp=1),generated_token_counts=dict(main=8,probe=1,estimate=0))]
            put_rows(root/Path(rel).parent/'executions.jsonl',ops)
            result=reports._offline_cost(root,dict(model_key='m',train_archive='results/paper-v0.2/{campaign_id}/collection/m/k3'),cd,
                dict(validation_seals={rel:'h'},selected_epoch=40,candidate_scores=[dict(count=1,total_tokens=9)]),proof,[])
            self.assertEqual((result['eligible_questions'],result['roots'],result['selected_epoch']),(1,2,40))
            self.assertEqual(result['collection_sampled_tokens'],10)
            self.assertEqual(result['collection_worker_recorded_tokens'],12)
            self.assertEqual(result['validation_shard_attempt_wall_seconds'],30)
            self.assertEqual(result['validation_successful_tokens'],9)
            self.assertEqual(result['validation_observed_attempt_tokens'],dict(main=11,probe=2,estimate=0))
            self.assertTrue(result['validation_elapsed_is_lower_bound'])
            self.assertFalse(result['validation_token_counts_complete'])


class PreviousReportTests(unittest.TestCase):
    def test_legacy_baselines_only_complete_first_three(self):
        import sys
        from runner.paper_store import put,put_rows
        with patch.object(sys,'path',[str(Path(__file__).resolve().parents[1]/'scripts'),*sys.path]):
            import paper_first_three as old
        baseline=next(c for c in csv_rows('RUN_MATRIX.csv') if c['method']=='Vanilla')
        cfg=baseline['config_id']
        raw=[dict(config_id=cfg,method='Vanilla',model_key=baseline['model_key'],dataset=d,repeat=r,
                  questions=n,correct=n if r in (1,4) else 0,accuracy_pct=100 if r in (1,4) else 0,
                  G_main=n*r,G_probe=0,G_estimate=0,total_tokens_per_question=r,
                  truncation_rate=0,legal_events=0,requested_S=0,actual_S=0,no_event_questions=n,
                  main_budget_truncations=0,main_calls=n,probe_calls=0,estimate_calls=0)
             for d,n in old.SIZES.items() for r in (1,2,3,4)]
        raw.append(dict(raw[0],model_key='deepseek-r1-distill-qwen-14b',
                        config_id='DeepSeek-R1-Distill-Qwen-14B__Vanilla'))
        with tempfile.TemporaryDirectory() as t,patch.object(old,'digest',return_value=old.PREVIOUS):
            root=Path(t)
            put(root/'release/lock.json',dict(source_digest=old.PREVIOUS,inputs={}))
            def compute():
                put(root/'reports/E1/summary.json',dict(campaign='trial',complete_rounds=len(raw),release_digest=old.PREVIOUS))
                put_rows(root/'reports/E1/rounds.jsonl',raw)
                results=old.summarize(root)['results']
                self.assertEqual(set(results),{cfg})
                return results[cfg]
            result=compute()
            self.assertAlmostEqual(result['macro']['accuracy_pct'],100/3)
            self.assertEqual(result['macro']['total_tokens_per_question'],2)
            raw.pop(2)
            self.assertIsNone(compute()['macro'])
            self.assertEqual(compute()['missing'],{'MATH500':[3]})
            raw.append(raw[0])
            with self.assertRaises(ValueError):compute()

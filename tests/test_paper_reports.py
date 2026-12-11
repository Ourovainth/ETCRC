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
    def test_four_rounds_five_datasets_shared_refs(self):
        sizes={'MATH500':2,'AMC23':1,'AIME24':1,'AIME25':1,'GPQA_D':1}
        alias=dict(zip(('math','amc','aime','aime25','gpqa'),sizes))
        panel=[dict(dataset=d,question_id=f'{d}/{i}') for d,k in alias.items() for i in range(sizes[k])]
        vanilla=next(r for r in csv_rows('RUN_MATRIX.csv') if r['model_key']=='qwen3-8b' and r['method']=='Vanilla')
        suppress=next(r for r in csv_rows('RUN_MATRIX.csv') if r['model_key']=='qwen3-8b' and r['method']=='AlwaysSuppress')
        with tempfile.TemporaryDirectory() as t, patch.object(reports,'SIZES',sizes),patch.object(reports,'csv_rows',return_value=[vanilla,suppress]):
            root=Path(t)
            for row in (vanilla,suppress):
                own=row['experiment_owner']
                for d,ds in alias.items():
                    qs=[q for q in panel if q['dataset']==d]
                    for rep in range(1,5):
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
            out=reports.build(root,'campaign','lock',panel)
            e1=json_rows(root/'reports/E1/macro.jsonl')[0]
            self.assertEqual(e1['accuracy_pct'],20)
            self.assertAlmostEqual(e1['total_tokens_per_question'],3.6)
            self.assertEqual(out['unique_answers_in_complete_rounds'],48)
            e2=json_rows(root/'reports/E2/macro.jsonl')[1]
            self.assertEqual(e2['vanilla_tokens_saved_pct'],58)
            self.assertEqual(e2['suppression_rate'],1)
            e1refs=json_rows(root/'reports/E1/refs.jsonl')
            e2refs=json_rows(root/'reports/E2/refs.jsonl')
            self.assertEqual(e1refs,[r for r in e2refs if r['generation_owner']=='E1'])
            from runner.paper_store import put
            put(root/'conflicts/test.json',dict(conflicts=[str((folder(root,suppress,'AIME24',1)/'shards/s0000/grades.jsonl').relative_to(root))]))
            out=reports.build(root,'campaign','lock',panel)
            self.assertEqual(out['stages']['E2']['macro_cells'],1)
            self.assertEqual(out['stages']['E2']['dataset_cells'],9)
            self.assertTrue(json_rows(root/'reports/E2/missing.jsonl'))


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
            put(col/'0000/result.json',dict(cost=dict(gpu_sampled_tokens=10)))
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
                    ids=['q'],schema='etcrc-paper-v0.2-tree',profile_id='collect_natural_b16384',budget=16384,think_ratio=None,force_think_close=False),'campaign','freeze')
            put(col/'workers/run.json',dict(version=proof.version,producer=producer,one_gpu_hours=.05,completed_indices=[0],gpu_sampled_tokens=12))
            rel='controllers/m/head/validation/e40/r01/shards/s0000/COMPLETE.json'
            ops=[dict(elapsed_seconds=10,unresolved_calls=1,elapsed_is_lower_bound=True,exact_finished_call_tokens=False,
                      execution=dict(tp=1),generated_token_counts=dict(main=3,probe=1,estimate=0)),
                 dict(elapsed_seconds=20,unresolved_calls=0,elapsed_is_lower_bound=False,exact_finished_call_tokens=True,
                      execution=dict(tp=1),generated_token_counts=dict(main=8,probe=1,estimate=0))]
            put_rows(root/Path(rel).parent/'executions.jsonl',ops)
            result=reports._offline_cost(root,dict(model_key='m',train_archive='results/paper-v0.2/{campaign_id}/collection/m/k3'),cd,
                dict(validation_seals={rel:'h'},candidate_scores=[dict(count=1,total_tokens=9)]),proof,[])
            self.assertEqual(result['collection_sampled_tokens'],10)
            self.assertEqual(result['collection_worker_recorded_tokens'],12)
            self.assertEqual(result['validation_shard_attempt_wall_seconds'],30)
            self.assertEqual(result['validation_successful_tokens'],9)
            self.assertEqual(result['validation_observed_attempt_tokens'],dict(main=11,probe=2,estimate=0))
            self.assertTrue(result['validation_elapsed_is_lower_bound'])
            self.assertFalse(result['validation_token_counts_complete'])

from pathlib import Path
import tempfile
import unittest
from runner.paper_cells import run_shard,check_seal
from runner.paper_store import digest,put,json_rows,read,file_hash,put_rows
from runner.paper_attempt import Attempt
from runner.paper_transfer import export_bundle,import_bundle
from paper_test_host import fixture_shard


class Attempts(unittest.TestCase):
    def test_broken_attempt_counts_delivered_probe_only(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)/'host';folder=root/'E1_main/qwen3-8b/testcase/test/GPQA_D/r01/shards/s0000'
            key=dict(model_key='qwen3-8b',config_id='testcase',release_digest='lock',campaign='t',stage='E1',
                     profile='eval_ratio06_b16384',dataset='GPQA_D',repeat=1,engine_seed=2026103005)
            qs=[dict(question_id='q')]
            from runner.profiles import PAPER_MODELS
            host=dict(model='qwen3-8b',release='lock',revision=PAPER_MODELS['qwen3-8b']['revision'],environment={'fixture':True});h=digest(host)
            put(root/'release/hosts'/h/'environment.json',host)
            def broken(qs,sink):
                sink('start','q','1','probe');sink('end','q','1','probe',7);sink('start','q','2','main')
                raise MemoryError('abort')
            def grade(q,a):return dict(q,correct=1)
            with self.assertRaises(MemoryError):
                run_shard(folder,key,0,qs,broken,grade,execution=dict(host_digest=h,concurrency=2,command=['fixture']))
            self.assertFalse((folder/'COMPLETE.json').exists())
            def good(q):yield dict(q[0],G_main=2,G_probe=0,G_estimate=0,visible='A',calls=[dict(role='main',ids=[1,2])],events=[])
            fixture_shard(root,folder,key,0,qs,good,grade)
            ops=json_rows(folder/'executions.jsonl');self.assertEqual(len(ops),2)
            failed=next(o for o in ops if o['status']=='failed')
            self.assertEqual(failed['generated_token_counts'],{'probe':7,'main':0,'estimate':0})
            self.assertEqual(failed['unresolved_calls'],1)
            self.assertFalse(failed['exact_finished_call_tokens'])
            self.assertEqual(json_rows(folder/'answers.jsonl')[0]['total_tokens'],2)
            rel=str(folder.relative_to(root));bundle=Path(td)/'bundle';dest=Path(td)/'dest'
            export_bundle(root,bundle,[rel+'/COMPLETE.json'],release_digest='lock',campaign_id='t')
            self.assertTrue(any((bundle/'payload/release/hosts').rglob('environment.json')))
            import_bundle(bundle,dest,release_digest='lock',campaign_id='t')
            check_seal(dest/rel,key)
            pf=next((dest/'release/hosts').glob('*/prefill/*.json'));original=read(pf)
            put(pf,dict(original,checks=[]))
            with self.assertRaisesRegex(ValueError,'prefill checks'):check_seal(dest/rel,key)
            put(pf,dict(original,extra_field=0))
            with self.assertRaisesRegex(ValueError,'Changed sealed prefill'):check_seal(dest/rel,key)
            old=read(folder/'COMPLETE.json');f=folder/'calls.jsonl';calls=json_rows(f)
            calls[0]['output_ids'].append(3);put_rows(f,calls);old['file_sha256']['calls.jsonl']=file_hash(f);put(folder/'COMPLETE.json',old)
            with self.assertRaisesRegex(ValueError,'Token costs'):check_seal(folder,key)
    def test_incomplete_journal_keeps_observed_cost_lower_bound(self):
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td);a=Attempt(folder,None)
            a.call('start','q','req','main')
            with a.journal.open('ab') as f:f.write(b'{"incomplete":')
            [r]=Attempt.rows(folder)
            self.assertTrue(r['elapsed_is_lower_bound']);self.assertTrue(r['journal_tail_missing'])
            self.assertEqual(r['status'],'interrupted');self.assertEqual(r['unresolved_calls'],1)

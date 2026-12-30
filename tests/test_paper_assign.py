import sys
import io
from contextlib import redirect_stderr
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from paper_assign import assign, stream_commands
from runner.paper_campaign import options, main, _tree_row


class StaticAssignments(unittest.TestCase):
    def test_disjoint_complete_matrix_and_retry(self):
        parser=options()
        for stage,n,total in [('test',4896,117504),('validation',432,10800),('collect',160,4000)]:
            first=list(assign('example',['b','a'],stage))
            retry=list(assign('example',['a','b'],stage,attempt=2))
            self.assertEqual((len(first),sum(r['expected_questions'] for r in first)),(n,total))
            repeats={r['science_key']['repeat'] for r in first}
            self.assertEqual(repeats, {None} if stage=='collect' else {1,2,3})
            self.assertEqual(len({r['science_id'] for r in first}),n)
            self.assertEqual([r['science_id'] for r in first],[r['science_id'] for r in retry])
            self.assertEqual([r['assignment_id'] for r in first],[r['assignment_id'] for r in retry])
            self.assertTrue(all(x['lease_id']!=y['lease_id'] and x['attempt_id']!=y['attempt_id'] for x,y in zip(first,retry)))
            for row in first[::83]:
                args=parser.parse_args(row['argv'][2:]);k=row['science_key']
                self.assertEqual((args.model,args.shard,args.repeat,args.epoch),(k['model_key'],k['shard'],k['repeat'],k['epoch']))
                if args.command=='tree': self.assertTrue(args.test_only)
                if stage=='test': self.assertEqual(args.dataset,k['dataset'])

    def test_tree_leases_resolve_to_their_own_controller_or_collection(self):
        parser=options()
        for stage in ('collect','validation','test'):
            seen=set()
            for row in assign('example',['a','b'],stage):
                key=row['science_key']
                pair=key['model_key'],key['config_id']
                if pair in seen or row['argv'][2] not in ('collect','validate','tree'):continue
                seen.add(pair)
                r=_tree_row(parser.parse_args(row['argv'][2:]))
                if stage=='collect':
                    self.assertTrue(r['train_archive'].endswith('/collection/'+'/'.join(pair)))
                else:
                    self.assertEqual(r['config_id'],key['config_id'])
            self.assertEqual(len(seen),8 if stage=='collect' else 12)

    def test_subset_rejects_duplicates_and_invalid_panels(self):
        for opts in (['--shards','0,0'], ['--shards','-1,0'], ['--shards','0,,2'],
                     ['--shard','0','--shards','1'], ['--shards','0,2']):
            with self.subTest(opts=opts), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(['vanilla','--model','qwen3-8b','--dataset','AMC23',*opts])

    def test_streams_cover_exactly_each_sites_own_non_contiguous_leases(self):
        parser=options()
        for stage in ('test','validation','collect'):
            rows=list(assign('paper',['b','a'],stage,model='qwen3-8b'))
            self.assertFalse(any(r['serial_latency'] for r in rows))
            leases={r['lease_id']:r for r in rows}
            streams=list(stream_commands(rows))
            self.assertLess(len(streams),len(rows))
            self.assertCountEqual([i for s in streams for i in s['lease_ids']],list(leases))
            for stream in streams:
                args=parser.parse_args(stream['argv'][2:])
                group=[leases[k] for k in stream['lease_ids']]
                self.assertIsNone(args.shard)
                self.assertEqual(args.shards,tuple(x['science_key']['shard'] for x in group))
                self.assertEqual(stream['expected_questions'],sum(x['expected_questions'] for x in group))
                for x in group:
                    self.assertEqual(stream['site'],x['site'])
                    old=parser.parse_args(x['argv'][2:])
                    self.assertEqual(vars(args),dict(vars(old),shard=None,shards=args.shards))

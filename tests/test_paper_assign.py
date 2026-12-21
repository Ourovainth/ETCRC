import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from paper_assign import assign
from runner.paper_campaign import options


class StaticAssignments(unittest.TestCase):
    def test_disjoint_complete_matrix_and_retry(self):
        parser=options()
        for stage,n,total in [('test',8568,201096),('validation',756,18900),('collect',180,4500)]:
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

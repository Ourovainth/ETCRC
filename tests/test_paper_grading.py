import os
from pathlib import Path
import subprocess
import time
import unittest

from runner.paper_grade import checked_symbolic_call, Grader
from runner.profiles import ROOT
from treecore.math500_policy import grade_math500, grade_paper_leaf


class GradingTests(unittest.TestCase):
    def test_archived_strict_policy_last_complete_box_only_in_final_answer(self):
        self.assertEqual(grade_paper_leaf(r'</think> \boxed{9} \boxed{\frac{2}{4}} \boxed{','1/2','EOS')['correct'],1)
        text=r'</think> \boxed{42} and \boxed{'
        self.assertEqual(grade_paper_leaf(text,'42','EOS')['correct'],1)
        self.assertEqual(grade_math500(text,'42','EOS')['correct'],0)
        self.assertEqual(grade_paper_leaf(r'\boxed{42}</think> \boxed{','42','EOS')['correct'],0)
        self.assertEqual(grade_paper_leaf(text,'42','MAX_NEW_TOKENS')['correct'],0)

    def test_grader_worker_timeout_stays_pending(self):
        executable=Path(os.getenv('ETCRC_GRADE_PY',ROOT/'.venv-grade/bin/python'))
        scorer=Path(os.getenv('ETCRC_SCORER',ROOT/'.scorer'))
        if not executable.is_file() or not (scorer/'deps').is_dir():
            self.skipTest('separate scorer environment required')
        import json
        # Patch only the symbolic comparison. Exercise the actual paper worker and parser.
        script = """from runner import paper_grade
import time, sys
orig=paper_grade.load_grader
def patched():
    score=orig()
    from utils import grader
    grader.symbolic_equal=lambda a,b: time.sleep(float(sys.argv[1])) or True
    return score
paper_grade.load_grader=patched
paper_grade.worker()
"""
        request=[dict(question_id='toy',dataset='math',reference='y'),dict(visible=r'\boxed{x}',termination='EOS')]
        env=dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,[ROOT/'src',ROOT/'vendor'])))
        for delay,status,correct in [('0','graded',1),('3.1','grader_error',None)]:
            out=subprocess.run([str(executable),'-c',script,delay],env=env,
                               input=json.dumps(request)+'\n',capture_output=True,text=True,check=True,timeout=30)
            result=json.loads(out.stdout.splitlines()[-1])
            self.assertEqual((result['status'],result['correct']),(status,correct))

    def test_failed_worker_start_is_cleaned_up(self):
        with Grader(executable='/bin/false') as grader:
            result=grader(dict(question_id='toy'),dict(visible='',termination='EOS'))
            self.assertIsNone(grader.proc)
            self.assertEqual((result['status'],result['correct']),('grader_error',None))

    def test_inner_timeout_and_child_failure(self):
        def respond(delay,queue):
            time.sleep(delay)
            queue.put(True)
        def fail(queue):
            import os
            os._exit(1)
        self.assertIs(checked_symbolic_call(respond,0),True)
        with self.assertRaises(TimeoutError):checked_symbolic_call(respond,2,timeout=.02)
        with self.assertRaises(RuntimeError):checked_symbolic_call(fail)

"""Persistent, separately installed DEER grader. Failures stay pending for review."""
import json
import os
import re
import select
import subprocess
import sys
from pathlib import Path

from .profiles import ROOT

GUARD = re.compile(r"""__|[\x00;'"\x60]|\b(import|eval|exec|compile|open|lambda|globals|locals|getattr|setattr|builtins|subprocess|os|sys)\b""")
GRADER_VERSION = 'deer-visible-v1'
DATASETS = {'math','amc','aime','aime25','gpqa'}


def visible_text(tokenizer, text):
    """Use the same visible completion as Online._question, including for truncated leaves."""
    ids = tokenizer.encode(text, add_special_tokens=False)
    return tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)


def _tex_spacing(value):
    # A TeX thick space is presentation only. Never pass a semicolon to the parser.
    return re.sub(r'(?<!\\)\\;', ' ', value)


def checked_symbolic_call(func,*args,timeout=3,**kwargs):
    """The pinned grader child writes one boolean. Missing output is an error."""
    import multiprocessing
    from queue import Empty
    from contextlib import ExitStack
    with ExitStack() as stack:
        ctx=multiprocessing.get_context('fork')
        queue=ctx.Queue()
        stack.callback(queue.close)
        child=ctx.Process(target=func,args=(*args,queue),kwargs=kwargs)
        child.start()
        try:
            child.join(timeout)
            if child.is_alive():
                raise TimeoutError('symbolic comparison timed out')
            if child.exitcode:
                raise RuntimeError(f'symbolic comparison exited with status {child.exitcode}')
            try:return queue.get(timeout=1)
            except Empty as exc:raise RuntimeError('symbolic comparison returned no result') from exc
        finally:
            if child.is_alive():child.kill();child.join()
            child.close()


def load_grader():
    path=Path(os.getenv('ETCRC_SCORER',ROOT/'.scorer'))
    sys.path[:0]=[str(path/'antlr47'),str(path/'deps'),str(ROOT/'vendor/deer_score')]
    import latex2sympy2
    sys.path.pop(0)
    for name in list(sys.modules):
        if name=='antlr4' or name.startswith('antlr4.'):sys.modules.pop(name)
    from utils import grader
    grader.call_with_timeout=checked_symbolic_call
    from utils.parser import extract_answer,parse_ground_truth,strip_string

    def grade(q, ans):
        dataset=q.get('dataset','math')
        if dataset not in DATASETS:raise ValueError(f'Unknown grader dataset {dataset}')
        pred=extract_answer(ans['visible'],dataset)
        gold=parse_ground_truth({'answer':q['reference']},dataset)[1]
        pred, gold = _tex_spacing(pred), _tex_spacing(gold)
        review=any(GUARD.search(str(x)) for y in (gold,pred) for x in (y,strip_string(y)))
        failed=ans['termination']=='METHOD_CONFIDENCE_FAILURE'
        correct=0 if failed else None if review else int(grader.check_is_correct(pred,gold))
        return dict(question_id=q['question_id'],correct=correct,pred=pred,gold=gold,grader_version=GRADER_VERSION,
                    status='review' if correct is None else 'graded',termination=ans['termination'])
    return grade


def worker():
    import contextlib
    with contextlib.redirect_stdout(sys.stderr):
        score=load_grader()
    print(json.dumps({'ready':True}),flush=True)
    for line in sys.stdin:
        q,ans=json.loads(line)
        try:
            with contextlib.redirect_stdout(sys.stderr):
                result=score(q,ans)
        except Exception as exc:
            result=dict(question_id=q['question_id'],correct=None,status='grader_error',error=type(exc).__name__+': '+str(exc))
        print(json.dumps(result),flush=True)


class Grader:
    def __init__(self, executable=None, timeout=60):
        self.executable=executable or os.getenv('ETCRC_GRADE_PY') or str(ROOT/'.venv-grade/bin/python')
        self.timeout=timeout
        self.proc=None
    def start(self):
        env={**os.environ,'PYTHONPATH':os.pathsep.join(map(str,[ROOT/'src',ROOT/'vendor']))}
        self.proc=subprocess.Popen([self.executable,'-m','runner.paper_grade'],stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE,env=env,text=True,start_new_session=True)
        if self.line(90)!={'ready':True}:raise RuntimeError('Grader did not start')
    def line(self,seconds):
        if not select.select([self.proc.stdout],[],[],seconds)[0]:raise TimeoutError('grader timeout')
        data=self.proc.stdout.readline()
        if not data:raise RuntimeError('grader exited unexpectedly; check scorer environment')
        return json.loads(data)
    def __call__(self,q,ans):
        payload=[{k:q[k] for k in ('question_id','dataset','reference') if k in q},
                 {k:ans[k] for k in ('visible','termination')}]
        try:
            if self.proc is None:self.start()
            self.proc.stdin.write(json.dumps(payload)+'\n');self.proc.stdin.flush()
            result = self.line(self.timeout)
            if (not isinstance(result, dict) or result.get('question_id') != q['question_id']
                    or (result.get('status') != 'grader_error' and result.get('grader_version') != GRADER_VERSION)):
                raise RuntimeError('Invalid or incompatible DEER result')
            return result
        except (OSError,RuntimeError,json.JSONDecodeError) as exc:
            self.close()
            return dict(question_id=q['question_id'],correct=None,status='grader_error',error=str(exc))
    def close(self):
        if self.proc is not None:
            import signal
            try:os.killpg(self.proc.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            self.proc.wait()
            self.proc.stdin.close();self.proc.stdout.close();self.proc=None
    def __enter__(self):return self
    def __exit__(self,*args):self.close()

if __name__=='__main__':worker()

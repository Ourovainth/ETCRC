"""CPU regressions for cross-shard dispatch, ordering, leases and recovery."""
import itertools
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace as N
from unittest.mock import patch

from paper_test_host import fixture_online_host, fixture_shard
from runner.paper_campaign import blocks, ident, test_folder as cell_path
from runner.paper_cells import check_seal, run_stream
from runner.paper_online import Online
from runner.paper_review import PendingGrades
from runner.paper_store import file_hash, json_rows, lock, resolve_config


def grade(q, answer):
    return dict(question_id=q['question_id'], correct=1)


class StreamTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        row = resolve_config('qwen3-4b', 'as')
        self.qs = [dict(question_id=str(i), dataset='math') for i in range(52)]
        self.key = ident('version', 'test', row, 'E2', 'MATH500', 1, self.qs)
        self.cell = cell_path(self.root, row, 'MATH500', 1)
        host, self.engine = fixture_online_host(self.root, self.key, concurrency=4)
        self.execution = dict(host_digest=host, concurrency=4)
        self.folders = [self.cell/'shards'/f's{i:04d}' for i in range(3)]

    def answer(self, q):
        return dict(question_id=q['question_id'], method='AlwaysSuppress', stage='E2', dataset='math',
                    repeat=1, G_main=1, G_estimate=0, G_probe=0, calls=[dict(role='main',ids=[4])],
                    events=[], visible='4', termination='EOS', engine_instance=self.engine)

    def generate(self, todo, observe):
        for q in todo:
            qid = q['question_id']
            observe('start', qid, qid, 'main')
            observe('end', qid, qid, 'main', 1)
            yield self.answer(q)

    def stream(self, generate, grader=grade, **kw):
        run_stream(self.cell, self.key, blocks(self.qs), generate, grader, execution=self.execution, **kw)

    def verify(self):
        for i, qs in blocks(self.qs):
            folder = self.folders[i]
            ids = [q['question_id'] for q in qs]
            seal = check_seal(folder, self.key, questions=qs)
            self.assertEqual((seal['shard_id'], seal['count']), (i, len(qs)))
            self.assertEqual([a['question_id'] for a in json_rows(folder/'answers.jsonl')], ids)
            self.assertFalse((folder/'progress').exists())

    def test_real_dispatcher_keeps_refilling_and_seals_later_shard_first(self):
        second_done = threading.Event()
        live, started = {}, []
        def add(rid, prompt, params):
            live[rid] = prompt['prompt_token_ids'][0]
            started.append(live[rid])
            self.assertLessEqual(len(live), 4)

        def step():
            # Simulate question zero taking longer than all later questions.
            rid = next((key for key, i in live.items() if i != 0), None)
            if rid is None:
                self.assertTrue(second_done.wait(5), 'Second shard never sealed while question 0 was active')
                self.assertFalse((self.folders[0]/'COMPLETE.json').exists())
                rid = next(iter(live))
            del live[rid]
            return [N(request_id=rid, outputs=[N(token_ids=[4])], finished=True)]

        def question(q, method, stage, repeat, checkpoint, submit, start):
            submit([int(q['question_id'])], 1, [], dict(mode='native', ledger_role='main', phase='answer'))
            return self.answer(q)

        online = object.__new__(Online)
        online.seed, online.concurrency, online.counter = self.key['engine_seed'], 4, itertools.count()
        online.cfg = dict(source=dict(eos_ids=[4]))
        online._question = question
        online.engine = N(llm_engine=N(add_request=add, step=step, abort_request=lambda ids: None))
        def generate(todo, observe):
            return online.run('AlwaysSuppress', todo, stage='E2', repeat=1, call_observer=observe)
        with patch.dict(sys.modules, {'vllm': N(SamplingParams=N),
                                     'vllm.sampling_params': N(RequestOutputKind=N(FINAL_ONLY=1))}):
            self.stream(generate, on_seal=lambda i: second_done.set() if i==1 else None)
        self.assertCountEqual(started, range(52))
        self.verify()
        for i, qs in blocks(self.qs):
            op, = json_rows(self.folders[i]/'executions.jsonl')
            self.assertEqual(op['generated_token_counts']['main'], len(qs))
            self.assertCountEqual(op['generated_question_ids'], [q['question_id'] for q in qs])

    def test_disjoint_subset_leaves_other_workers_and_paths_untouched(self):
        with lock(self.folders[1]/'.work.lock'):
            run_stream(self.cell, self.key, blocks(self.qs, (0, 2)), self.generate, grade,
                       execution=self.execution)
            self.assertEqual([x.name for x in self.folders[1].iterdir()], ['.work.lock'])
        seen = []
        def rest(todo, observe):
            for a in self.generate(todo, observe):
                seen.append(a['question_id'])
                yield a
        self.stream(rest)
        self.assertEqual(seen, [str(i) for i in range(25, 50)])
        self.verify()

    def test_grade_while_decoding_and_defer_only_unresolved_shard(self):
        grading, later = threading.Event(), threading.Event()
        def slow(q, a):
            if q['question_id']=='0':
                grading.set()
                self.assertTrue(later.wait(5), 'Grading blocked decoding')
                return dict(question_id='0', correct=None)
            return grade(q, a)
        def generate(todo, observe):
            for a in self.generate(todo, observe):
                if a['question_id']=='25':
                    self.assertTrue(grading.wait(5))
                    later.set()
                yield a
        with self.assertRaises(PendingGrades):
            self.stream(generate, slow)
        self.assertEqual([(p/'COMPLETE.json').exists() for p in self.folders], [False, True, True])
        self.stream(lambda *args: self.fail('Replayed a cached answer'))
        self.verify()

    def test_preexisting_seal_partial_progress_and_interruption(self):
        first = self.folders[0]
        fixture_shard(self.root, first, self.key, 0, self.qs[:25], lambda qs: map(self.answer, qs), grade)
        original = file_hash(first/'COMPLETE.json')
        generated = []
        def interrupt(todo, observe):
            for i, answer in enumerate(self.generate(todo, observe)):
                generated.append(answer['question_id'])
                yield answer
                if i==2: raise RuntimeError('interrupted')
        with self.assertRaisesRegex(RuntimeError, 'interrupted'): self.stream(interrupt)
        self.assertEqual(generated, ['25','26','27'])
        def resume(todo, observe):
            for answer in self.generate(todo, observe):
                generated.append(answer['question_id'])
                yield answer
        self.stream(resume)
        self.stream(lambda *args: self.fail('Engine started on a sealed cell'))
        self.assertEqual(generated, [str(i) for i in range(25,52)])
        self.assertEqual(file_hash(first/'COMPLETE.json'), original)
        self.verify()

    def test_never_steal_a_live_shard_or_generate_before_a_known_conflict(self):
        with lock(self.folders[1]/'.work.lock'):
            with self.assertRaisesRegex(RuntimeError, 'Shard in use'):
                self.stream(lambda *_: self.fail('Started a duplicate job'))
            self.assertFalse(list(self.cell.rglob('assignment.json')))
        self.stream(self.generate)
        self.verify()

    def test_incomplete_stream_cannot_publish_a_partial_shard(self):
        def truncated(todo, observe):
            yield next(self.generate(todo, observe))
        with self.assertRaisesRegex(RuntimeError, 'incomplete work'):
            self.stream(truncated)
        self.assertFalse(list(self.cell.rglob('COMPLETE.json')))
        self.stream(self.generate)
        self.verify()

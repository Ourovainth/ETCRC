"""End-to-end CPU test of the independent timing protocol. No model scores."""
from contextlib import nullcontext, redirect_stdout, redirect_stderr
import io
import os
from pathlib import Path
from types import SimpleNamespace
import shutil
import tempfile
import unittest
from unittest.mock import patch

from paper_test_host import fixture_online_host
from runner import paper_campaign as cli, paper_e6 as e6, paper_latency as timing
from runner.paper_store import contract, csv_rows, file_hash, json_rows, lock, matrix_path, put, read, resolve_config
from runner.paper_transfer import export_bundle, import_bundle


class TimingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.root = self.work/'source'
        self.fit = cli.controller(self.root, resolve_config(timing.MODEL, 'tree'))/'fit'
        self.fit.mkdir(parents=True)
        ck = self.fit/'e40.pt'
        ck.write_bytes(b'CPU test')
        winner = dict(file=ck.name, sha256=file_hash(ck))
        put(self.fit/'selected.json', dict(selected_epoch=40, release_digest='freeze', checkpoint=winner))
        self.questions = [dict(question_id=q, dataset={'AIME24':'aime','AMC23':'amc'}[ds],
                               question='What is two plus two?', reference='4')
                          for ds, ids in timing.panel_ids().items() for q in ids]
        for m in timing.METHODS:
            key = dict(model_key=timing.MODEL, config_id=resolve_config(timing.MODEL, m)['config_id'],
                       release_digest='freeze', stage='E6')
            host, self.instance = fixture_online_host(self.root, key, gpu='GPU-unit, Test')
        self.rt = dict(_host_digest=host, gpu='4')
        self.seen, self.warm, self.resets = [], [], 0
        self.fail_after = None
        self.enterContext(patch.object(e6, 'verified_controller', return_value=(winner, {}, None)))
        self.enterContext(patch.object(e6, 'ensure_fidelity'))
        self.enterContext(patch.object(e6, 'Grader', return_value=nullcontext(
            lambda q, a: dict(question_id=q['question_id'], correct=1))))
        engine = SimpleNamespace(run=self.run_engine, prepare_timing=self.prepare_timing,
                                 reset_prefix_cache=self.reset_prefix_cache)
        self.online = self.enterContext(patch.object(e6, 'Online', return_value=nullcontext(engine)))
        self.pids = self.enterContext(patch.object(timing, '_compute_pids', return_value=[os.getpid()]))
        self.enterContext(redirect_stdout(io.StringIO()))

    def prepare_timing(self, method, checkpoint):
        self.assertEqual(checkpoint is not None, method == 'ETCRC')
        return dict(method=method, actor_preloaded=method=='ETCRC')

    def reset_prefix_cache(self):
        self.resets += 1
        return True

    def run_engine(self, method, questions, *, stage, repeat, checkpoint, concurrency, call_observer=None):
        q, = questions
        qid = q['question_id']
        self.assertEqual(concurrency, 1)
        self.assertIn(repeat, timing.REPEATS)
        self.assertEqual(self.online.call_args.kwargs['seed'], timing.seed_for_repeat(repeat))
        if stage == 'warmup':
            self.warm.append((repeat, method))
            yield dict(question_id=qid, engine_instance=self.instance)
            return
        self.assertEqual(stage, 'E6')
        self.assertTrue(q['measure_latency'])
        if self.fail_after == len(self.seen):
            raise RuntimeError('simulated interruption')
        self.seen.append((repeat, method, qid))
        rid = f'{method}-{qid}'
        call_observer('start', qid, rid, 'main')
        call_observer('end', qid, rid, 'main', 1)
        calls = [dict(role='main', ids=[4], num_cached_tokens=0, started_ns=1, finished_ns=3)]
        yield dict(question_id=qid, dataset=q['dataset'], method=method, stage=stage, repeat=repeat,
                   visible='4', termination='EOS', G_main=1, G_probe=0, G_estimate=0, events=[],
                   calls=calls, engine_instance=self.instance, max_active=1, prefill_requests=1,
                   started_ns=0, finished_ns=1000, seconds=1e-6)

    def execute(self, rt=None, root=None):
        return e6.run(root or self.root, 'cpu-test', 'freeze', [], list(reversed(self.questions)), rt)

    def test_exclusive_before_loading_engine_and_no_implicit_generation(self):
        with self.assertRaisesRegex(ValueError, 'Incomplete standalone'):
            self.execute()
        with lock(self.root/'E6_timing/.run.lock'), self.assertRaises(BlockingIOError):
            self.execute(self.rt)
        self.pids.return_value = [1]
        with self.assertRaisesRegex(RuntimeError, 'GPU is busy'):
            self.execute(self.rt)
        self.online.assert_not_called()
        self.assertFalse((timing.base(self.root)/'device.json').exists())

    def test_restart_complete_panel_transfer_and_rebuild(self):
        self.fail_after = 140 + 28  # interrupt the second round after one full shard
        with self.assertRaisesRegex(RuntimeError, 'simulated interruption'):
            self.execute(self.rt)
        self.assertEqual(len(list(timing.base(self.root).rglob('COMPLETE.json'))), 9)
        self.assertEqual(len(list(timing.base(self.root).rglob('answer.json'))), 3)
        with self.assertRaisesRegex(ValueError, 'Incomplete standalone'):
            self.execute()
        self.assertEqual(read(self.root/'reports/E6/standalone/means.json'), [])
        self.fail_after = None
        status = self.execute(self.rt)
        self.assertEqual((status['complete'], status['requests'], status['missing']), (4, 420, []))
        self.assertEqual(self.seen, [(r, m, q['question_id']) for r in timing.REPEATS
                                     for m in timing.METHODS for q in self.questions])
        self.assertEqual(self.warm, [(1, 'Vanilla'), (1, 'ETCRC'), (2, 'Vanilla'),
                                     (2, 'Vanilla'), (2, 'ETCRC'), (3, 'Vanilla'), (3, 'ETCRC')])
        self.assertEqual(self.resets, 421)  # includes one interrupted question
        out = Path(status['path'])
        pairs = json_rows(out/'paired_speedups.jsonl')
        self.assertEqual([(p['method'], p['question_id']) for p in pairs],
                         [('ETCRC', q) for q in timing.panel_ids()['AIME24']])
        self.assertEqual(len(list(timing.base(self.root).rglob('COMPLETE.json'))), 24)
        self.assertEqual(self.execute(self.rt), status)
        self.assertEqual(self.execute(), status)
        self.assertEqual([c.kwargs['seed'] for c in self.online.call_args_list],
                         [2026103005, 2026103006, 2026103006, 2026103007])
        self.assertEqual(read(out/'summary.json')['repeat_ids'], [1, 2, 3])
        self.assertEqual(read(out/'summary.json')['engine_seeds'], list(timing.SEEDS))
        self.assertEqual([m['rounds'] for m in read(out/'means.json')], [3]*4)
        self.assertEqual(len(self.seen), 420)
        self.assertFalse((self.root/'E1_main').exists())
        target, bundle = self.work/'target', self.work/'bundle'
        args = dict(campaign_id='cpu-test', release_digest='freeze')
        export_bundle(self.root, bundle, [str(timing.base(self.root).relative_to(self.root))], **args)
        shutil.copytree(self.fit, target/self.fit.relative_to(self.root))
        with lock(target/'E6_timing/.run.lock'), self.assertRaises(BlockingIOError):
            import_bundle(bundle, target, **args)
        import_bundle(bundle, target, **args)
        copy = Path(self.execute(root=target)['path'])
        self.assertEqual(read(copy/'means.json'), read(out/'means.json'))
        self.assertEqual(json_rows(copy/'requests.jsonl'), json_rows(out/'requests.jsonl'))
        put(timing.base(target)/'extra/r02/shards/s0000/COMPLETE.json', {})
        with self.assertRaisesRegex(ValueError, 'Unexpected E6 shard'):
            self.execute(root=target)
        self.assertEqual(json_rows(copy/'requests.jsonl'), [])


    def test_frozen_full_panels_and_e1_controller(self):
        self.assertEqual(timing.MODEL, 'deepseek-r1-distill-qwen-7b')
        self.assertEqual(timing.METHODS, ('Vanilla', 'ETCRC'))
        self.assertEqual(timing.DATASETS, ('AIME24', 'AMC23'))
        self.assertEqual(timing.COUNTS, {'AIME24': 30, 'AMC23': 40})
        spec = contract()
        self.assertEqual(spec['expected']['e6_extra_test_answers'], 420)
        panel = timing.panel_ids()
        timing.verify_index(panel, spec['panels']['e6_timing'])
        for ds in timing.DATASETS:
            with self.assertRaises(ValueError):
                timing.verify_index({**panel, ds: panel[ds][::-1]}, spec['panels']['e6_timing'])
        row = resolve_config(timing.MODEL, 'tree')
        self.assertEqual((row['experiment_owner'], row['feature_family'], row['train_depth']),
                         ('E1', 'full_hidden', '3'))
        self.assertNotEqual(row['config_id'], resolve_config(timing.MODEL, 'tree', e4=True)['config_id'])

    def test_job_matrix_and_cli_split_run_from_cpu_check(self):
        jobs = [r for r in csv_rows('AUXILIARY_MATRIX.csv') if r['task_kind']=='E6']
        self.assertEqual(len(jobs), 4)
        self.assertEqual(sum(int(r['planned_units']) for r in jobs), 420)
        self.assertEqual({r['variant'] for r in jobs},
                         {m+'__'+d for m in timing.METHODS for d in timing.DATASETS})
        for r in jobs:
            m, ds = r['variant'].split('__')
            self.assertEqual((r['model_key'], r['repeat_count'], int(r['planned_units'])),
                             (timing.MODEL, '3', 3*timing.COUNTS[ds]))
            row = resolve_config(timing.MODEL, m)
            self.assertEqual((row['experiment_owner'], r['stage_profile']), ('E1', row['online_profile']))
            for repeat in (1, 2, 3):
                self.assertEqual(matrix_path(self.root, r['output_dir'])/f'r{repeat:02d}',
                                 timing.cell(self.root, row, ds, repeat))
        with (patch.object(cli, 'panels', return_value=([], [], self.questions)),
              patch.object(cli, 'runtime', return_value=self.rt) as runtime,
              patch.object(cli, 'preflight') as preflight,
              patch.object(e6, 'run', return_value={}) as dispatch):
            args = ['e6', '--workspace', str(self.work)]
            cli.main(args)
            self.assertIsNone(dispatch.call_args.args[-1])
            runtime.assert_not_called()
            preflight.assert_not_called()
            cli.main([*args, '--gpu', '4'])
            self.assertEqual(runtime.call_args.args[0].model, timing.MODEL)
            self.assertEqual(preflight.call_args.args[1], timing.MODEL)
            self.assertIs(dispatch.call_args.args[-1], self.rt)

    def test_cli_rejects_modified_timing_protocol(self):
        for opts in (['--model','qwen3-8b'], ['--model',timing.MODEL,'--e4'],
                     ['--model','qwen3-4b'], ['--batch-size','2'], ['--repeat','1'],
                     ['--dataset','AMC23'], ['--shards','0,1'], ['--background']):
            with self.subTest(opts=opts), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cli.main(['e6', *opts])

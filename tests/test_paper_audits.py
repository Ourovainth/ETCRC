"""CPU-only fixtures for E1 → E5 and independent E6. No model or benchmark results."""
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as N
import tempfile
import unittest
from unittest.mock import patch

import torch

from paper_test_host import fixture_online_host, fixture_shard
from runner import paper_audits as audit, paper_latency as latency, paper_e6 as e6
from runner.paper_campaign import controller, ident, test_folder as cell_path
from runner.paper_online import Online
from runner.paper_repeats import REPEATS
from runner.paper_store import digest, file_hash, json_rows, put, put_rows, read, resolve_config
from runner.paper_transfer import export_bundle, import_bundle
from runner.paper_worker import PaperWorker
from runner.profiles import PAPER_MODELS, paper_config

MODEL = 'deepseek-r1-distill-qwen-7b'  # E5 fixture
GPU = 'GPU-unit, test'
DEV = 'GPU-unit'
CAMPAIGN = 'cpu-test'
LOCK = 'freeze'
REV = PAPER_MODELS[MODEL]['revision']
SOURCE = paper_config(dict(revision=REV), MODEL)['source']
CUE, END, CLOSE = SOURCE['trigger_ids'][0], SOURCE['eos_ids'][0], SOURCE['close_think_id']
HOST = digest(dict(model=MODEL, release=LOCK, revision=REV, environment=dict(fixture=True, gpu=GPU)))
PANEL = {'MATH500': [dict(question_id=q, question=q, dataset='math', reference='x') for q in ('a', 'b')],
         'AMC23': [dict(question_id='c', question='c', dataset='amc', reference='x')]}
TIMING_PANEL = {'AIME24': [dict(q, dataset='aime') for q in PANEL['MATH500']], 'AMC23': PANEL['AMC23']}


def phases(ids, prefix=()):
    n = len(ids)-1+len(prefix)
    calls = [dict(role='main', phase='thinking', ids=ids[:-1], prompt_ids=[10]+list(prefix), limit=9830-len(prefix)),
             dict(role='main', phase='answer', ids=ids[-1:], prompt_ids=[10]+list(prefix)+ids[:-2]+[198,ids[-2],271], limit=16384-n)]
    return dict(calls=calls, transition_reason='natural', forced_close=False, thinking_tokens=n,
                thinking_content_tokens=n-1, answer_limit=16384-n, answer_tokens=1, termination='EOS')


def grade(q, a):
    return dict(question_id=q['question_id'], correct=int(a['visible'] == 'x'))


def event(step, candidate, chosen, action):
    return dict(kind='sr18', step=step, main_step=step, candidate=candidate,
                requested_action=action, actual_action=action, committed_id=chosen)


class E5ProtocolTests(unittest.TestCase):
    def test_full_math_both_models_and_cli(self):
        from runner import paper_campaign as campaign
        from runner.paper_store import contract, csv_rows
        spec = contract()
        panel = spec['panels']['e5_candidate_pool']
        models = [MODEL, 'deepseek-r1-distill-llama-8b']
        self.assertEqual(panel['models'], models)
        self.assertEqual((panel['size'], panel['target_per_model']), (500, 500))
        self.assertEqual(len({q['question_id'] for q in csv_rows(panel['file'])}), 500)
        for key in ('e5_target_pairs', 'e5_max_new_continuations'):
            self.assertEqual(spec['expected'][key], 3000)
        rows = [r for r in csv_rows('AUXILIARY_MATRIX.csv') if r['task_kind'] == 'E5']
        self.assertEqual([r['model_key'] for r in rows], models)
        for row in rows:
            self.assertEqual((row['repeat_count'], row['planned_units'], row['stage_profile']),
                             ('3', '1500', 'eval_ratio06_b16384'))
            self.assertIn('/E5_score/'+row['model_key']+'/', row['output_dir'])
        with patch.object(campaign, 'run', return_value={}) as run, patch('builtins.print'):
            for model in models:
                campaign.main(['e5', '--model', model])
            with self.assertRaises(SystemExit):
                campaign.main(['e5', '--model', 'qwen3-8b'])
            self.assertEqual([c.args[0].model for c in run.call_args_list], models)


class ReuseTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.root = self.work/'campaign'
        self.dest = self.work/'destination'
        self.release = dict(campaign_id=CAMPAIGN, release_digest=LOCK)
        self.rt = dict(_host_digest=HOST, gpu='0')
        self.ck = self.install_controller(self.root)
        self.sha = file_hash(self.ck)
        self.order = [dict(question_id=q) for q in ('b', 'a')]
        index = patch.object(audit, 'csv_rows', return_value=self.order)
        index.start()
        self.addCleanup(index.stop)
        self.cursor = 0

    def install_controller(self, root, model=MODEL):
        fit = controller(root, resolve_config(model, 'tree'))/'fit'
        fit.mkdir(parents=True)
        file = fit/'e40.pt'
        file.write_bytes(b'test-controller')
        put(fit/'selected.json', dict(selected_epoch=40, release_digest=LOCK,
                                     checkpoint=dict(file=file.name, sha256=file_hash(file))))
        return file

    def make_cell(self, ds, method, rep, trigger=True, source_alt=9, *, standalone=False, model=MODEL):
        qs = (TIMING_PANEL if standalone or ds == 'AIME24' else PANEL)[ds]
        row = resolve_config(model, method)
        source = paper_config(dict(revision=PAPER_MODELS[model]['revision']), model)['source']
        cue, close, end = source['trigger_ids'][0], source['close_think_id'], source['eos_ids'][0]
        stage = 'E6' if standalone else 'E1'
        key = ident(LOCK, CAMPAIGN, row, stage, ds, rep, qs, self.sha if method == 'ETCRC' else None)
        host, _ = fixture_online_host(self.root, key, gpu=GPU)
        if standalone:
            key['timing_protocol'] = latency.PROTOCOL
            put(latency.base(self.root)/'device.json', dict(protocol=latency.PROTOCOL,host_digest=host,gpu_uuid=DEV))
            loc = latency.cell(self.root, row, ds, rep)/'shards/s0000'
        else:
            loc = cell_path(self.root, row, ds, rep)/'shards/s0000'

        def generate(questions):
            for q in questions:
                qid = q['question_id']
                hit = trigger and method == 'Vanilla' and qid == 'a'
                at = rep-1 if ds == 'MATH500' else 1
                ids = [6]*at + [cue] + [8]*(2-at) + [close, end] if hit else [6, close, end]
                trace = [dict(event(at, cue, cue, 'A'), alternative_measured=not standalone and source_alt is not None,
                              alternative_id=None if standalone else source_alt)] if hit else []
                self.cursor += 20_000_000_000
                clock = self.cursor
                duration = ((2 if standalone else rep) if method == 'Vanilla' else 1) * 1_000_000_000
                prepared = dict(method=method, actor_preloaded=method == 'ETCRC')
                timing = dict(protocol=latency.PROTOCOL if standalone else 'E1-serial-v2', host_digest=host, gpu_uuid=DEV, reset_requested=True,
                              first_cached_tokens=0,
                              engine_instance='0'*32, before_pids=[2], after_pids=[2], prepared=prepared,
                              warmup='synthetic-warmup', utc_start_ns=clock, utc_end_ns=clock+duration+40)
                meta = phases(ids)
                calls = meta['calls']
                calls[0].update(num_cached_tokens=0, started_ns=clock+1, finished_ns=clock+100)
                calls[1].update(num_cached_tokens=1, started_ns=clock+200, finished_ns=clock+275)
                yield dict(question_id=qid, method=method, stage=stage, repeat=rep, prompt_ids=[10],
                           output_ids=ids, **meta, events=trace, visible='x', G_main=len(ids),
                           G_probe=0, G_estimate=0, max_active=1,
                           prefill_requests=len(calls), seconds=duration/1e9,
                           started_ns=clock, finished_ns=clock+duration, timing=timing)
        fixture_shard(self.root, loc, key, 0, qs, generate, grade, gpu=GPU)
        return loc

    def report(self, conflicts=(), root=None):
        with patch('runner.policy.Actor', return_value=N(predict=lambda h: h[0])):
            return audit.build_audit_reports(root or self.root, campaign=CAMPAIGN, lock=LOCK,
                checkpoints={MODEL: (self.ck, self.sha)}, evaluation_rows=sum(PANEL.values(), []),
                conflicts=conflicts)

    def replay(self, scores=(.25,.25,.25), alternatives=(9,9,9)):
        generated = []

        def run(method, questions, *, stage, repeat, checkpoint, call_observer):
            self.assertEqual((method, stage, checkpoint), ('E5Suppress', 'E5', self.ck))
            for q in questions:
                qid, p = q['question_id'], q['intervention']
                self.assertEqual((qid, p['prefix_ids'], p['candidate']), ('a', [6]*(repeat-1), CUE))
                self.assertEqual((p['phase'], p['repeat']), (audit.PHASES[repeat-1], repeat))
                self.assertNotIn('allow', p)
                generated.append((qid, repeat))
                prob, alt = scores[repeat-1], alternatives[repeat-1]
                ids = [alt, CLOSE, END]
                e = dict(event(0, CUE, alt, 'S'), alternative_id=alt, p_S=prob, precommit_hidden=[prob],
                         replay_candidate=CUE if repeat != 2 else 7, replay_alternative=9)
                meta = phases(ids, p['prefix_ids'])
                for c in meta['calls']:
                    call_observer('start', qid, c['phase'], 'main')
                    call_observer('end', qid, c['phase'], 'main', len(c['ids']))
                yield dict(question_id=qid, stage=stage, method=method, dataset='math', repeat=repeat, prompt_ids=[10],
                           prefix_length=repeat-1, checkpoint_key=p['checkpoint_key'], output_ids=ids,
                           **meta,
                           events=[e], alternative_id=alt, p_S=prob, candidate=CUE,
                           G_main=len(ids), G_estimate=0, G_probe=0, visible='x', engine_instance='0'*32)
        with patch('runner.paper_online.Online', side_effect=lambda *a, **kw: nullcontext(N(run=run))), \
             patch('runner.policy.Actor', return_value=N(predict=lambda h: h[0])), \
             patch('runner.paper_grade.Grader', side_effect=lambda: nullcontext(grade)):
            result = audit.run_e5(self.root, MODEL, CAMPAIGN, LOCK, PANEL['MATH500'],
                                  self.rt, self.ck, self.sha, 1)
        return result, generated

    def test_missing_e1_alternative_evidence_is_rejected(self):
        for rep in REPEATS:
            self.make_cell('MATH500', 'Vanilla', rep, source_alt=None)
        with self.assertRaisesRegex(ValueError, 'Vanilla alternative evidence'):
            self.replay()

    def test_only_s_is_generated_resume_and_portable_delivery(self):
        for r in REPEATS:
            self.make_cell('MATH500', 'Vanilla', r)
        result, generated = self.replay()
        self.assertEqual(generated, [('a', r) for r in REPEATS])
        self.assertEqual(result, dict(eligible=1, prefixes=3, pairs=3, shortfall=499))
        self.assertEqual(self.replay()[1], [])
        self.assertEqual(self.report()['E5']['complete'], 1)
        out = self.root/'reports/E5'
        pairs = json_rows(out/'pairs.jsonl')
        self.assertEqual([(p['A_tokens'], p['S_tokens']) for p in pairs], [(5, 3), (4, 3), (3, 3)])
        b = read(out/'summary.json')['complete'][0]['bins'][0]
        self.assertEqual((b['prefixes'], b['both_correct'], b['both_correct_mean_tokens_saved']), (3, 3, 1))
        self.assertTrue((out/(MODEL+'.svg')).is_file())
        self.install_controller(self.dest)
        bundle = self.work/'bundle'
        export_bundle(self.root, bundle, ['E5_score/'+MODEL], **self.release)
        self.assertEqual(len(list((bundle/'payload/E1_main').rglob('COMPLETE.json'))), 3)
        import_bundle(bundle, self.dest, **self.release)
        self.assertEqual(self.report(root=self.dest)['E5']['complete'], 1)
        self.assertEqual(json_rows(self.dest/'reports/E5/pairs.jsonl'), pairs)
        self.assertEqual(self.report(['E1_main/'+MODEL])['E5']['complete'], 0)
        self.assertFalse((out/(MODEL+'.svg')).exists())
        self.assertFalse(json_rows(out/'pairs.jsonl'))

    def test_per_phase_score_bins_and_drift_survive_restart(self):
        for rep in REPEATS:
            self.make_cell('MATH500', 'Vanilla', rep)
        scores = (.25, .25002, .94)
        self.assertEqual(len(self.replay(scores)[1]), 3)
        self.assertFalse(self.replay()[1])
        self.assertEqual(self.report()['E5']['complete'], 1)
        pairs = json_rows(self.root/'reports/E5/pairs.jsonl')
        self.assertEqual([p['p_S'] for p in pairs], list(scores))
        self.assertEqual([p['phase'] for p in pairs], list(audit.PHASES))
        summary = read(self.root/'reports/E5/summary.json')['complete'][0]
        self.assertEqual([b['pairs'] for b in summary['bins']], [1,1,0,1])
        self.assertEqual(summary['candidate_drift'], 1)
        self.assertEqual(summary['by_phase']['middle']['candidate_drift'], 1)

    def test_wrong_historical_alternative_is_retryable_before_seal(self):
        for rep in REPEATS:
            self.make_cell('MATH500', 'Vanilla', rep)
        with self.assertRaisesRegex(ValueError, 'original E1 logits'):
            self.replay(alternatives=(9, 10, 9))
        base = self.root/'E5_score'/MODEL/audit.S_CONFIG
        self.assertEqual(len(list((base/'r01').rglob('COMPLETE.json'))), 1)
        self.assertFalse(list((base/'r02').rglob('answer.json')))
        self.assertEqual(self.replay()[1], [('a',2),('a',3)])
        self.assertEqual(self.report()['E5']['complete'], 1)

    def test_e1_measured_alternative_cannot_silently_change(self):
        for rep in REPEATS:
            self.make_cell('MATH500', 'Vanilla', rep, source_alt=10)
        with self.assertRaisesRegex(ValueError, 'original E1 logits'):
            self.replay()
        self.assertFalse(list((self.root/'E5_score').rglob('COMPLETE.json')))
        self.assertEqual(len(self.replay(alternatives=(10,10,10))[1]), 3)
        self.assertEqual(self.report()['E5']['complete'],1)

    def timing_report(self, conflicts=(), root=None):
        root = root or self.root
        winner = dict(file='e40.pt', sha256=self.sha)
        with patch.object(e6, 'verified_controller', return_value=(winner, {}, None)):
            for i,rel in enumerate(conflicts):
                put(root/'conflicts'/f'{i}.json', dict(conflicts=[rel]))
            try:
                return e6.report(root, CAMPAIGN, LOCK, [], TIMING_PANEL)
            finally:
                for i in range(len(conflicts)):
                    (root/'conflicts'/f'{i}.json').unlink()

    def test_serial_e1_cannot_populate_or_overwrite_independent_timing(self):
        if MODEL != latency.MODEL:
            self.install_controller(self.root, latency.MODEL)
        for ds in latency.DATASETS:
            for method in latency.METHODS:
                for r in REPEATS:
                    self.make_cell(ds, method, r, model=latency.MODEL)
        legacy = self.root/'reports/E6/means.json'
        put(legacy, ['archived'])
        self.assertEqual(self.timing_report()['complete'], 0)
        self.assertNotIn('E6',self.report())
        self.assertEqual(read(legacy),['archived'])

    def make_timing_panel(self):
        if MODEL != latency.MODEL:
            self.install_controller(self.root, latency.MODEL)
        for repeat in REPEATS:
            for method in latency.METHODS:
                for ds in latency.DATASETS:
                    loc = self.make_cell(ds, method, repeat, standalone=True, model=latency.MODEL)
        return loc

    def test_e6_rereads_the_first_call_not_just_the_timing_claim(self):
        loc = self.make_timing_panel()
        calls = json_rows(loc/'calls.jsonl')
        for bad in (None, 1, False):
            calls[0]['num_cached_tokens'] = bad
            put_rows(loc/'calls.jsonl', calls)
            receipt = read(loc/'COMPLETE.json')
            receipt['file_sha256']['calls.jsonl'] = file_hash(loc/'calls.jsonl')
            put(loc/'COMPLETE.json', receipt)
            self.assertEqual(self.timing_report()['complete'], 0)
            self.assertIn('cold first',read(self.root/'reports/E6/standalone/summary.json')['missing'][0]['reason'])
            self.assertEqual(json_rows(self.root/'reports/E6/standalone/requests.jsonl'), [])

    def test_empty_and_missing_are_distinct(self):
        for r in REPEATS[:-1]:
            self.make_cell('MATH500', 'Vanilla', r, trigger=False)
        with self.assertRaises(FileNotFoundError):
            self.replay()
        self.make_cell('MATH500', 'Vanilla', REPEATS[-1], trigger=False)
        self.assertEqual(self.replay(), (dict(eligible=0, prefixes=0, pairs=0, shortfall=500), []))
        self.assertEqual(self.report()['E5']['complete'], 1)
        self.assertEqual(read(self.root/'reports/E5/summary.json')['complete'][0]['prefixes'], 0)

    def test_no_partial_or_stale_e6_results(self):
        loc = self.make_timing_panel()
        self.assertEqual(self.timing_report()['complete'], 4)
        out = self.root/'reports/E6/standalone'
        means = read(out/'means.json')
        self.assertEqual([m['mean_seconds'] for m in means], [2, 1]*2)
        self.assertEqual(means[1]['mean_tokens'], 3)
        rows = json_rows(out/'paired_speedups.jsonl')
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]['time_speedup'], 2)
        self.assertEqual(rows[0]['token_speedup'], 5/3)
        self.assertEqual(rows[1]['token_speedup'], 1)
        self.assertEqual(len(json_rows(out/'requests.jsonl')), 18)
        self.assertEqual(self.timing_report([str(loc.relative_to(self.root))])['complete'], 0)
        self.assertEqual(read(out/'means.json'), [])
        self.assertFalse(json_rows(out/'paired_speedups.jsonl'))
        (loc/'calls.jsonl').write_bytes(b'')
        self.assertEqual(len(self.timing_report()['missing']), 1)
        self.assertIn('checksum', read(out/'summary.json')['missing'][0]['reason'])


class InterventionTests(unittest.TestCase):
    def test_s_below_threshold_then_allow_and_keep_original_thinking_cap(self):
        cfg = dict(sr18={'Wait': 0, 'But': 1}, source=dict(trigger_ids=[0, 1], close_think_id=4,
                   eos_ids=[5]), formal_main_budget=16384, think_ratio=.6)
        worker = PaperWorker()
        head = N(compute_logits=lambda h: h.clone())
        worker.get_model = lambda: head
        worker.install_paper(cfg)
        worker.paper_actors['frozen'] = N(family='FullHidden',
                                           predict_tensor=lambda h, c: torch.tensor([.125]))
        spec = dict(mode='E5Suppress', call_key='test', prefix_length=9828,
                    expected_candidate=0, source_alternative=2, checkpoint='frozen')
        req = N(num_tokens=9829, prompt_token_ids=[8]*9829, sampling_params=N(extra_args=dict(paper=spec)))
        worker.model_runner = N(input_batch=N(req_ids=['r']), requests={'r': req}, seq_lens=N(np=[9829]))
        logits = torch.tensor([[6., 5., 4., 1., 0., 0.]])
        for expected in (2, 0):
            self.assertEqual(head.compute_logits(logits).argmax().item(), expected)
            req.num_tokens += 1
            worker.model_runner.seq_lens.np[0] += 1
        events = worker.take_paper_trace('test')['events']
        self.assertEqual([e.get('actual_action') for e in events], ['S', 'A'])
        self.assertEqual(events[0]['p_S'], .125)
        self.assertEqual(events[0]['precommit_hidden'], logits[0].tolist())
        self.assertFalse(any(e.get('forced_close') for e in events))
        spec['source_alternative'] = 1
        req.num_tokens = worker.model_runner.seq_lens.np[0] = 9829
        with self.assertRaisesRegex(ValueError, 'Invalid E5 source decision'):
            head.compute_logits(logits)

    def test_prefill_subtracts_prefix_and_grades_complete_solution(self):
        online = Online.__new__(Online)
        online.cfg = paper_config(dict(revision=REV), MODEL)
        online.seed, online.cgrs_ids, online.model_key = 2026103005, [], MODEL
        online.tok = N(decode=lambda ids, **kwargs: ' '.join(map(str, ids)),
                       encode=lambda text, **kwargs: list(map(int, text.replace('</think>',str(CLOSE)).split())))
        point = dict(prompt_ids=[10], candidate=CUE, prefix_ids=[7, 6], step=2, checkpoint_key='k', repeat=1, source_alternative=9)
        q = dict(PANEL['MATH500'][0], intervention=point)
        calls = []

        def submit(ids, limit, stops, spec):
            calls.append((ids, limit, spec.get('prefix_length'), spec.get('expected_candidate')))
            tokens = [9, CUE, CLOSE] if spec['phase']=='thinking' else [END]
            answer = N(prompt_token_ids=ids, outputs=[N(token_ids=tokens, stop_reason=None, finish_reason='stop')])
            events = [dict(event(0, CUE, 9, 'S'), alternative_id=9, p_S=.2, precommit_hidden=[.2], replay_candidate=CUE, replay_alternative=9),
                      event(1, CUE, CUE, 'A')]
            return answer, dict(tokens=tokens, events=events if len(tokens)>1 else [], rows=[])

        with patch('runner.paper_online.encode', return_value=[10]):
            a = online._question(q, 'E5Suppress', 'E5', 1, 'ck', submit, 1)
        self.assertEqual(calls, [([10, 7, 6], 9828, 2, CUE),([10,7,6,9,CUE,CLOSE],16379,None,None)])
        self.assertEqual((a['G_main'], a['prefill_requests']), (4, 2))
        self.assertTrue(a['visible'].startswith('7 6 9 '))
        from runner.paper_cells import pack_calls
        call = [dict(c,question_id=q['question_id']) for c in pack_calls(a)]
        point['question_id'] = q['question_id']
        args = (a, point, call, a['events'], SOURCE)
        self.assertEqual(audit.verify_s(*args, lambda h: h[0]), .2)
        with self.assertRaisesRegex(ValueError, 'frozen controller'):
            audit.verify_s(*args, lambda h: .7)
        with self.assertRaisesRegex(ValueError, 'Incomplete event'):
            audit.verify_s(a, point, call, a['events'][:1], SOURCE, lambda h: h[0])
        with self.assertRaisesRegex(ValueError, 'original budget'):
            audit.verify_s(a, point, [dict(call[0], limit=16384),call[1]], a['events'], SOURCE, lambda h: h[0])

    def test_strict_thirds_permutation_is_complete_and_outcome_blind(self):
        def row(*steps):
            return dict(question_id='q', prompt=[4], tokens=[CUE]*6+[END],
                        events={i: CUE for i in steps}, alternatives={i: 9 for i in steps},
                        thinking_content_tokens=6, correct=0, answer_sha256='sha')
        rows = [row(0,2), row(1), row(4,5)]
        points, excluded = audit.phase_points(MODEL, rows, 17)
        self.assertIsNone(excluded)
        self.assertEqual([p['phase'] for p in points], ['middle','early','late'])
        self.assertEqual([p['step'] for p in points[:2]], [2,1])
        self.assertEqual([p['repeat'] for p in points], list(REPEATS))
        changed = [dict(r, correct=1, answer_sha256='different') for r in rows]
        again, _ = audit.phase_points(MODEL, changed, 17)
        self.assertEqual([p['checkpoint_key'] for p in points], [p['checkpoint_key'] for p in again])
        for last in (row(), row(1,3), dict(row(4),alternatives={4:None})):
            missing, reason = audit.phase_points(MODEL, rows[:2]+[last], 17)
            self.assertFalse(missing)
            self.assertNotIn('late', reason['3'])

    def test_bins_are_right_closed_and_one_pair_per_phase(self):
        points = [dict(checkpoint_key=(i,r), question_id=i, repeat=r, phase=phase)
                  for i in range(5) for r,phase in zip(REPEATS,audit.PHASES)]
        pairs = [dict(p, p_S=p['question_id']/4, A_correct=p['repeat'] <= 2, S_correct=p['repeat'] == 2,
                      A_tokens=15, S_tokens=5, candidate_drift=False, alternative_drift=False) for p in points]
        summary = audit.summarize_e5(points, pairs)
        self.assertEqual([b['pairs'] for b in summary['bins']], [6, 3, 3, 3])
        self.assertEqual(summary['bins'][0]['only_A_rate'], 1/3)
        self.assertEqual(summary['bins'][0]['both_correct_mean_tokens_saved'], 10)
        for invalid in (pairs[:-1], pairs+[pairs[0]], [pairs[1]]+pairs[1:],
                        [dict(pairs[0],p_S=float('nan'))]+pairs[1:]):
            with self.assertRaises(ValueError):
                audit.summarize_e5(points, invalid)
        with self.assertRaises(ValueError):
            audit.summarize_e5(points[:-1], pairs[:-1])


class TimingTests(unittest.TestCase):
    def test_warmup_reset_and_followup_calls_do_not_spawn_test_repeats(self):
        log = []

        class Engine:
            def prepare_timing(self, method, ck):
                log.append('prepare')
                return dict(method=method, actor_preloaded=False)

            def reset_prefix_cache(self):
                log.append('reset')

            def run(self, method, questions, *, stage, repeat, checkpoint, concurrency, call_observer=None):
                q, = questions
                log.append((stage, q['question_id'], concurrency))
                if stage == 'E6':
                    assert q['measure_latency']
                    call_observer('main')
                    call_observer('answer')
                    log.append('finish')
                yield dict(question_id=q['question_id'], engine_instance='abc', max_active=1,
                           calls=[dict(role='main',num_cached_tokens=0),dict(role='main',phase='answer',num_cached_tokens=6)])
        engine = Engine()
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(latency, 'check_host', return_value=dict(environment=dict(gpu=GPU))), \
             patch.object(latency, 'check_exclusive', return_value=[1]) as guard:
            rec = latency.prepare(engine, 'Vanilla', 1, None, Path(tmp), HOST, LOCK)
            rows = list(latency.timed_answers(engine, 'Vanilla', TIMING_PANEL['AIME24'], 1, None, rec, log.append))
            self.assertEqual(guard.call_count, 4)
            self.assertEqual(len(rows), 2)
            self.assertEqual(log, ['prepare', ('warmup', 'synthetic-warmup', 1),
                                   'reset', ('E6', 'a', 1), 'finish', 'main', 'answer',
                                   'reset', ('E6', 'b', 1), 'finish', 'main', 'answer'])
            with self.assertRaises(ValueError):
                latency.prepare(engine, 'Vanilla', 4, None, Path(tmp), 'other', LOCK)
            original = engine.run
            for cached in (None, 48, -1, False):
                def contaminated(*args, value=cached, **kwargs):
                    row, = original(*args, **kwargs)
                    row['calls'][0]['num_cached_tokens'] = value
                    yield row
                engine.run = contaminated
                with self.assertRaisesRegex(ValueError, 'cold first'):
                    list(latency.timed_answers(engine, 'Vanilla', TIMING_PANEL['AIME24'], 1, None, rec, log.append))
            engine.reset_prefix_cache = lambda: False
            with self.assertRaisesRegex(RuntimeError, 'reset'):
                list(latency.timed_answers(engine, 'Vanilla', TIMING_PANEL['AIME24'], 1, None, rec, log.append))

    def test_speedup_uses_matched_round_means_and_rejects_bad_seeds_and_partial_records(self):
        panel = {'AMC23': ['amc'], 'AIME24': ['aime']}
        records = []
        for repeat in REPEATS:
            for ds in latency.DATASETS:
                for method in latency.METHODS:
                    v = method == 'Vanilla'
                    start = 2*len(records)+1
                    records.append(dict(protocol=latency.PROTOCOL, dataset=ds, question_id=panel[ds][0],
                        method=method, repeat=repeat, engine_seed=latency.seed_for_repeat(repeat),
                        tokens=12 if v else repeat, seconds=6 if v else repeat,
                        host=HOST, gpu_uuid=DEV, start=start, end=start+1, first_cached_tokens=0))
        means, paired = latency.aggregate(records, panel)
        self.assertEqual(len(means), 4)
        self.assertEqual([m['rounds'] for m in means], [3]*4)
        self.assertEqual([m['mean_seconds'] for m in means], [6, 2, 6, 2])
        self.assertEqual([m['mean_tokens'] for m in means], [12, 2, 12, 2])
        self.assertEqual([r['question_id'] for r in paired], ['aime'])
        with self.assertRaises(ValueError):
            latency.aggregate([r for r in records if r['repeat']==1], panel)
        with self.assertRaises(ValueError):
            latency.aggregate(records+[dict(records[-1],start=50,end=51)], panel)
        self.assertEqual((paired[0]['token_speedup'], paired[0]['time_speedup']), (6., 3.))
        for changes in (dict(gpu_uuid='GPU-other'), dict(host='elsewhere'), dict(start=1),
                        dict(first_cached_tokens=1), dict(first_cached_tokens=False),
                        dict(seconds=float('nan')), dict(seconds=0), dict(tokens=0), dict(repeat=4),
                        dict(engine_seed=2026103005), dict(protocol='E6-serial-v1')):
            with self.assertRaises(ValueError):
                latency.aggregate(records[:-1]+[dict(records[-1], **changes)], panel)
        with self.assertRaises(ValueError):
            latency.aggregate(records[1:], panel)

    def test_main_scheduler_has_no_serial_timing_assignments(self):
        import sys
        with patch.object(sys, 'path', [str(Path(__file__).resolve().parents[1]/'scripts'), *sys.path]):
            from paper_assign import assign
        jobs = list(assign('cpu', ['z', 'a'], 'test'))
        serial = [j for j in jobs if j['serial_latency']]
        self.assertEqual(serial, [])
        self.assertEqual({j['site'] for j in jobs}, {'a', 'z'})
        self.assertEqual(sum(j['expected_questions'] for j in jobs),117504)

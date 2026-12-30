"""CPU fixtures for the dynamic ETCRC head, batched decisions and E5/E6."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest

import numpy as np
import torch

from runner import etcrc, paper_audits
from runner.paper_store import file_hash
from runner.paper_worker import PaperWorker
from runner.policy import Actor


class DynamicInferenceTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.cfg = dict(sr18={'Wait': 0, 'But': 1}, formal_main_budget=16384, think_ratio=.6,
                        source=dict(trigger_ids=[0, 1], close_think_id=4, eos_ids=[5]))

    def checkpoint(self, family='FullHidden', bias=.4):
        width = 40 if family.startswith('PCA') else 6
        dim = {'FullHidden': 6, 'PCA32': 32, 'Cheap': 19, 'PCA32+Cheap': 51}[family]
        prep = {}
        if family != 'Cheap':
            prep.update(mean=np.ones(width), scale=np.full(width, 2.))
        if family.startswith('PCA'):
            prep.update(basis=np.eye(32, width), pca_scale=np.full(32, 2.))
        if 'Cheap' in family:
            prep.update(cheap_mean=np.full(19, 3.), cheap_scale=np.full(19, 2.))
        np.savez(self.folder/'prep.npz', **prep)
        net = etcrc.network(dim)
        with torch.no_grad():
            for p in net.parameters():
                p.zero_()
            net[0].weight[0, -1] = 1.
            net[2].weight[0, 0] = .1
            net[2].bias.fill_(bias)
        path = self.folder/'actor.pt'
        torch.save(dict(method=etcrc.METHOD, family=family, dimension=dim, weights=net.state_dict(),
                        prep_sha256=file_hash(self.folder/'prep.npz'), center=torch.zeros(7),
                        spread=torch.ones(7), coef=torch.tensor([1., .1, 1., 0., .7, 0., 0., 0.])), path)
        return path

    def worker(self, path, mode='ETCRC', prefix=()):
        w = PaperWorker()
        model = torch.nn.Linear(6, 6)
        model.compute_logits = lambda h: model.raw.clone()
        w.get_model = lambda: model
        w.install_paper(self.cfg)
        self.assertTrue(w.preload_paper_actor(path))
        spec = dict(mode=mode, call_key='test', checkpoint=path)
        if mode == 'E5Suppress':
            spec.update(prefix_length=len(prefix), expected_candidate=0, source_alternative=2)
        ids = [1, 0, 9] + list(prefix)
        req = NS(num_tokens=len(ids), prompt_token_ids=ids, sampling_params=NS(extra_args=dict(paper=spec)))
        w.model_runner = NS(input_batch=NS(req_ids=['r']), requests={'r': req}, seq_lens=NS(np=[len(ids)]))

        def step(values):
            model.raw = torch.tensor([values], dtype=torch.float32)
            # A masked vocabulary entry may be -inf while the hidden state stays finite.
            out = model.compute_logits(model.raw.nan_to_num(neginf=0.))
            req.num_tokens += 1
            w.model_runner.seq_lens.np[0] += 1
            return out.argmax().item()
        return w, step

    def test_family_preprocessing_and_timing_preload(self):
        for family in ('FullHidden', 'Cheap', 'PCA32', 'PCA32+Cheap'):
            with self.subTest(family=family):
                path = self.checkpoint(family)
                w, _ = self.worker(path)
                actor = w.paper_actors[path]
                h = None if family == 'Cheap' else torch.full((2, actor.mean.numel()), 3.)
                c = torch.full((2, 19), 7.) if 'Cheap' in family else None
                context = torch.tensor([[0., 0., 0., 1., 0., 0., 0.],
                                        [.5, 1., 2., 0., 1., 0., 0.]])
                s = .4 + .1 * np.tanh(2. if 'Cheap' in family else 1.)
                threshold = 2 * np.tanh(np.array([0., .5 + .1 + 2. + .7])/2)
                expected = 1/(1+np.exp(threshold-s))
                np.testing.assert_allclose(actor.predict_tensor(h, c, context), expected, atol=1.e-7)
                self.assertAlmostEqual(actor.predict(None if h is None else h[1],
                                                      None if c is None else c[1], context[1]), expected[1])
                with self.assertRaisesRegex(ValueError, 'context'):
                    actor.predict_tensor(h, c)

    def test_rejects_corrupt_weights_threshold_or_nonfinite_input(self):
        path = self.checkpoint()
        actor = Actor(path)
        with self.assertRaisesRegex(ValueError, 'context'):
            actor.predict(torch.ones(6), context=torch.full((7,), float('inf')))
        with self.assertRaisesRegex(ValueError, 'Nonfinite'):
            actor.predict(torch.full((6,), float('inf')), context=torch.ones(7))
        for key, invalid in [('center', torch.zeros(6)), ('spread', torch.zeros(7)),
                             ('coef', torch.full((8,), float('nan'))), ('weights', None)]:
            state = torch.load(self.checkpoint(), map_location='cpu', weights_only=True)
            if key == 'weights':
                state[key]['0.weight'][0, 0] = torch.inf
            else:
                state[key] = invalid
            torch.save(state, path)
            with self.assertRaisesRegex(ValueError, 'threshold|head'):
                Actor(path)

    def test_context_tracks_suppressed_candidates_and_unsupported_fallback(self):
        w, step = self.worker(self.checkpoint())
        self.assertEqual(step([6, 5, 4, 0, 0, 0]), 2)
        self.assertEqual(step([5, 6, 4, 0, 0, 0]), 1)
        first, second = w.take_paper_trace('test')['events']
        self.assertEqual((first['actual_action'], first['logit_gap'], first['recent128']), ('S', 2., 0))
        self.assertEqual((second['actual_action'], second['family_id'], second['recent128']), ('A', 1, 1))
        self.assertGreater(first['p_S'], .5)
        self.assertLess(second['p_S'], .5)
        w, step = self.worker(self.checkpoint())
        self.assertEqual(step([6, 5, *([-torch.inf]*4)]), 0)
        e, = w.take_paper_trace('test')['events']
        self.assertEqual((e['fallback'], e['requested_action'], e['actual_action'], e['logit_gap']),
                         (True, 'S', 'A', 0.))

    def test_reordered_batch_preserves_per_request_history(self):
        path = self.checkpoint()
        w, _ = self.worker(path)
        runner = w.model_runner
        runner.input_batch.req_ids = ['r', 'q']
        runner.requests['q'] = NS(num_tokens=1, prompt_token_ids=[9], sampling_params=NS(
            extra_args=dict(paper=dict(mode='ETCRC', call_key='second', checkpoint=path))))
        runner.seq_lens.np = [3, 1]
        model = w.get_model()
        model.raw = torch.tensor([[6., 5., 4., 0., 0., 0.], [3., 5., 6., 0., 0., 0.]])
        self.assertEqual(model.compute_logits(model.raw).argmax(1).tolist(), [2, 2])
        for r in runner.requests.values():
            r.num_tokens += 1
        runner.input_batch.req_ids.reverse()
        runner.seq_lens.np = [2, 4]
        model.raw = model.raw[:1].repeat(2, 1)
        self.assertEqual(model.compute_logits(model.raw).argmax(1).tolist(), [2, 0])
        for key, expected in [('test', [(0, 0), (1, 1)]), ('second', [(1, 0)])]:
            events = w.take_paper_trace(key)['events']
            self.assertEqual([(e['decision_step'], e['recent128']) for e in events], expected)

    def test_e5_uses_recorded_pair_even_when_both_prefill_argmaxes_change(self):
        path = self.checkpoint(bias=-.5)
        w, step = self.worker(path, 'E5Suppress', [0, 3])
        # Historical candidate 0 and alternative 2. Re-prefill has a new
        # maximum at 3 and the historical signed gap is now negative.
        self.assertEqual(step([1, 2, 4, 6, 0, 0]), 2)
        self.assertEqual(step([1, 2, 4, 6, 0, 0]), 3)
        event, = w.take_paper_trace('test')['events']
        self.assertEqual((event['candidate'], event['alternative_id'], event['logit_gap']), (0, 2, -3))
        self.assertEqual((event['replay_candidate'], event['replay_alternative']), (3, 3))
        src = dict(self.cfg['source'], trigger_families={0: 0, 1: 1})
        point = dict(prefix_ids=[0, 3], step=2, candidate=0)
        self.assertAlmostEqual(paper_audits._replay_score(Actor(path), point, event, src), event['p_S'])

    def test_e5_prefix_restores_absolute_context_and_cpu_audit(self):
        # For step 130, positions 0 and 1 fall outside the last 128, position 2 is included.
        for prefix, recent in [([], 0), ([0, 1, 1] + [3]*126 + [0], 2)]:
            path = self.checkpoint(bias=-.5)
            w, step = self.worker(path, 'E5Suppress', prefix)
            self.assertEqual(step([6, 5, 4, 0, 0, 0]), 2)
            self.assertEqual(step([6, 5, 4, 0, 0, 0]), 0)
            first, second = w.take_paper_trace('test')['events']
            self.assertLess(first['p_S'], .5)
            self.assertEqual((first['step'], first['decision_step'], first['recent128']), (0, len(prefix), recent))
            self.assertEqual((first['actual_action'], second['actual_action']), ('S', 'A'))
            point = dict(prefix_ids=prefix, step=len(prefix), candidate=0)
            src = dict(self.cfg['source'], trigger_families={0: 0, 1: 1})
            actor = Actor(path)
            self.assertAlmostEqual(paper_audits._replay_score(actor, point, first, src), first['p_S'])
            for field in ('decision_step', 'recent128', 'family_id', 'candidate_logit', 'logit_gap',
                          'raw_score', 'threshold_logit', 'threshold'):
                with self.subTest(field=field), self.assertRaises(ValueError):
                    paper_audits._replay_score(actor, point, dict(first, **{field: first[field]+1}), src)


if __name__ == '__main__':
    unittest.main()

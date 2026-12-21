"""DEER must see the same response in the collector and in every online cell."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from paper_test_host import fixture_collection, fixture_shard
from runner import paper_tree as tree
from runner.paper_campaign import ident
from runner.paper_cells import check_seal
from runner.paper_collection_proof import CollectionProof
from runner.paper_grade import Grader, GRADER_VERSION
from runner.paper_review import PendingGrades, reviews
from runner.paper_store import read, json_rows, resolve_config
from runner.profiles import PAPER_MODELS, ROOT
from test_paper_tree import FakeEngine, TestGraderFixture, Tokenizer


class EchoTokenizer:
    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return list(text)

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        assert skip_special_tokens and not clean_up_tokenization_spaces
        return ''.join(ids).replace('<EOS>', '')


def guarded(q, a):
    return dict(question_id=q['question_id'], status='review', correct=None,
                pred="5'", gold=q['reference'], grader_version=GRADER_VERSION, termination=a['termination'])


class UnifiedGrading(unittest.TestCase):
    def setUp(self):
        self.tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(self.tmp)

    def require_scorer(self):
        executable = Path(os.getenv('ETCRC_GRADE_PY', ROOT/'.venv-grade/bin/python'))
        scorer = Path(os.getenv('ETCRC_SCORER', ROOT/'.scorer'))
        if not executable.is_file() or not (scorer/'deps').is_dir():
            self.skipTest('separate scorer environment required')

    def test_deer_worker_parity_including_intentional_percentage_equivalence(self):
        self.require_scorer()
        cases = [
            ('7', r'</think>\boxed{7}', 'EOS', 1),
            ('7', r'</think>\boxed{700}', 'EOS', 1),
            ('7', r'\boxed{7}</think> Final 8', 'EOS', 1),
            ('7', r'</think>\boxed{7', 'MAX_NEW_TOKENS', 1),
            ('7', r'\boxed{8}', 'EOS', 0),
            (r'-1, \; -5', r'\boxed{-1, -5}', 'EOS', 1),
        ]
        with Grader() as grader:
            for ref, text, reason, expected in cases:
                with self.subTest(text=text):
                    leaf = tree.grade_leaf(grader, EchoTokenizer(), self.root, 'version', 'q',
                                           text+'<EOS>', ref, reason)
                    online = grader(dict(question_id='q', dataset='math', reference=ref),
                                    dict(visible=text, termination=reason))
                    self.assertEqual(leaf, online)
                    self.assertEqual((leaf['correct'], leaf['grader_version']), (expected, GRADER_VERSION))
            for pred in ("5'", 'x;y', r'x\\;y'):
                result = grader(dict(question_id='q', dataset='math', reference='5'),
                                dict(visible='\\boxed{'+pred+'}', termination='EOS'))
                self.assertEqual((result['status'], result['correct']), ('review', None))
            self.assertEqual(grader(dict(question_id='q', dataset='math', reference='5'),
                                    dict(visible=r'\boxed{5}', termination='METHOD_CONFIDENCE_FAILURE'))['correct'], 0)

    def test_deer_correctness_reaches_every_training_path(self):
        self.require_scorer()

        class BoxTokenizer(Tokenizer):
            def encode(self, text, **kw):
                return list(text)

            def decode(self, ids, **kw):
                if kw.get('skip_special_tokens'):
                    return ''.join(ids).replace('EOS','')
                return super().decode(ids, **kw).replace('EOS',r'\boxed{700}EOS')

        class Engine(FakeEngine):
            def __init__(self,*args,**kwargs):
                super().__init__(*args,**kwargs)
                self.tokenizer = BoxTokenizer()

        model = 'qwen3-8b'
        rt, meta = fixture_collection(self.root, model, PAPER_MODELS[model]['revision'])
        archive = self.root/'collection'/model/'k3'
        questions = [dict(question_id='train', group_id='train', partition='train', reference='7',
                          difficulty_level=1)]
        with patch.object(tree,'NaturalEngine',Engine):
            tree.collect(rt,archive,questions,**meta,model_key=model,depth=3,
                         profile=dict(hidden_size=40,trigger_ids=[0],close_think_id=2,eos_ids=[3]),
                         encode_prompt=lambda t,q:[4])
        receipt = read(archive/'0000/result.json')
        raw = read(archive/'0000'/receipt['attempt']/'view.json')
        self.assertGreater(len(raw['carriers']),1)
        for carrier in raw['carriers'].values():
            g = carrier['grade']
            self.assertEqual((g['gold'], g['pred'], g['correct'], g['grader_version']),
                             ('7','700',1,GRADER_VERSION))
        for k in (1,2,3):
            paths = read(archive/f'views/k{k}/0000.json')['paths']
            self.assertTrue(paths)
            self.assertEqual({p['R'] for p in paths}, {1})

    def test_training_waits_for_guarded_leaf_and_reuses_original_generation(self):
        model = 'qwen3-8b'
        rt, meta = fixture_collection(self.root, model, PAPER_MODELS[model]['revision'])
        archive = self.root/'collection'/model/'k3'
        rows = [dict(question_id=str(i), group_id=str(i), partition='train', reference='5',
                     difficulty_level=1) for i in range(2)]
        options = dict(**meta, model_key=model, depth=3, profile=dict(hidden_size=40, trigger_ids=[0],
                       close_think_id=2, eos_ids=[3]), encode_prompt=lambda t,q: [1])
        submitted = []

        class Engine(FakeEngine):
            def add(self, request):
                submitted.append(request['id'])
                super().add(request)

        class Worker(TestGraderFixture):
            def __call__(self, q, a):
                if q['question_id']=='0':
                    return guarded(q,a)
                return super().__call__(q,a)

        with patch.object(tree, 'NaturalEngine', Engine), patch.object(tree, 'Grader', Worker):
            with self.assertRaises(PendingGrades):
                tree.collect(rt, archive, rows, **options)
            self.assertFalse((archive/'0000/result.json').exists())
            self.assertTrue((archive/'0001/result.json').exists())
            self.assertEqual(len(submitted), 2)
            self.assertEqual(len(list(archive.rglob('pending_grade.json'))), 1)
            item, = reviews(self.root, 'freeze')['pending']
            self.assertEqual(item['question_id'], '0')
            reviews(self.root, 'freeze', item['review_id'], 0, 'Prime in prediction changes answer')
            tree.collect(rt, archive, rows, **options)
            self.assertEqual(len(submitted), 2)
        self.assertFalse(list(archive.rglob('pending_grade.json')))
        self.assertTrue((archive/'0000/result.json').exists())
        grade = read(next((archive/'0000').rglob('outcome.json')))['grade']
        self.assertEqual((grade['correct'], grade['status']), (0,'reviewed'))
        manifest = read(archive/'manifest.json')
        self.assertEqual(manifest['grader'], GRADER_VERSION)
        with self.assertRaisesRegex(ValueError, 'DEER'):
            CollectionProof(self.root, dict(manifest, grader='old_strict'), 'campaign', 'freeze')

    def test_bound_review_is_explicit_and_never_regenerates_online_answer(self):
        row = resolve_config('qwen3-8b', 'as')
        qs = [dict(question_id='q', reference='5', dataset='math')]
        identity = ident('locked', 'campaign', row, 'E2', 'MATH500', 1, qs)
        folder = self.root/'cell/shards/s0000'
        issued = []
        def generate(qs):
            issued.append(True)
            yield dict(question_id='q', visible=r"\boxed{5'}", termination='EOS', events=[],
                       G_main=1, G_estimate=0, G_probe=0, calls=[dict(role='main',ids=[1])])
        def resume():
            return fixture_shard(self.root,folder,identity,0,qs,generate,guarded)
        for _ in range(2):
            with self.assertRaises(PendingGrades):
                resume()
        self.assertFalse((folder/'COMPLETE.json').exists())
        issue, = reviews(self.root,'locked')['pending']
        key = issue['review_id']
        for args in [('other',key,0,'review'), ('locked',key,None,'review'), ('locked',key,1,' ')]:
            with self.assertRaises(ValueError):
                reviews(self.root,*args)
        reviews(self.root,'locked',key,0,'Prime is not part of the reference')
        with self.assertRaises(ValueError):
            reviews(self.root,'locked',key,1,'different decision')
        resume()
        check_seal(folder,identity,questions=qs)
        self.assertEqual(issued,[True])
        self.assertEqual(reviews(self.root,'locked'),dict(pending=[]))
        sealed, = json_rows(folder/'grades.jsonl')
        self.assertEqual((sealed['review_id'],sealed['status'],sealed['correct']),(key,'reviewed',0))

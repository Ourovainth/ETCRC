import json
import unittest
from unittest.mock import Mock

from runner.cli import ROOT
from runner.prompt_baselines import generate_prompt_baseline


class PromptTest(unittest.TestCase):
    def setUp(self):
        self.settings = json.loads((ROOT/'configs/prompt_baselines.json').read_text())
        self.cfg = json.loads((ROOT/'configs/protocol.json').read_text())
        self.tok = Mock()
        self.tok.encode.side_effect = lambda text, **kw: list(text.encode())
        self.tok.decode.side_effect = lambda ids, **kw: bytes(ids).decode()
        self.tok.apply_chat_template.side_effect = lambda messages, **kw: list(
            (messages[-1]['content'] + '<|im_start|>assistant\n').encode())
        self.session = Mock()
        self.session.requests = []
        self.question = dict(question='2+2?', prompt=list(b'<|im_start|>assistant\n<think>\n'))

    def evaluate(self, method, replies):
        replies = iter(replies)
        def generate(prompt, limit):
            self.session.requests.append({})
            return None, list(next(replies)), {}
        self.session.generate.side_effect = generate
        return generate_prompt_baseline(self.session, self.tok, self.cfg, method, self.question, self.settings[method])

    def test_prefill_once(self):
        self.cfg['source']['eos_ids'] = [33]
        r = self.evaluate('NoThinking', [b'4!'])
        prefix = bytes(self.session.requests[0]['prompt_ids']).decode()
        self.assertEqual(prefix.count('<think>'), 1)
        self.assertTrue(prefix.endswith('Okay, I think I have finished thinking.\n</think>\n\n'))
        self.assertEqual((self.session.generate.call_count,r['G_main'],r['G_estimate']), (1,2,0))

    def test_soft_budget_and_ledger(self):
        self.cfg['source']['eos_ids'] = [33]
        reply = b'<think>[[99]]</think>Budget: [[3]]!'
        r = self.evaluate('TALE', [reply,b'four!'])
        self.assertEqual((r['estimated_budget'], r['G_main'], r['G_estimate']), (99,5,len(reply)))
        prompt,limit = self.session.generate.call_args.args
        self.assertIn(b'less than 99 tokens',bytes(prompt))
        self.assertEqual(limit,16384)

    def test_missing_and_zero_estimates_reach_answer_generation(self):
        for reply, expected in [(b'unknown', -1), (b'[[0]] then [[12]]', 0)]:
            with self.subTest(reply=reply):
                self.session.reset_mock()
                self.session.requests = []
                self.cfg['source']['eos_ids'] = [33]
                result = self.evaluate('TALE', [reply, b'4!'])
                self.assertEqual(result['estimated_budget'], expected)
                self.assertEqual(result['termination'], 'EOS')
                self.assertEqual(result['text'], '4!')
                self.assertEqual((result['G_main'], result['G_estimate']), (2, len(reply)))
                self.assertEqual([r['stage'] for r in self.session.requests], ['estimate', 'answer'])
                prompt, limit = self.session.generate.call_args.args
                self.assertIn(f'less than {expected} tokens'.encode(), bytes(prompt))
                self.assertEqual(limit, 16384)

    def test_replay_uses_original_full_tokens_and_only_generates_answer(self):
        for reply, expected in [(b'missing', -1), (b'[[0]]', 0), (b'[[7]]</think>unknown', 7)]:
            with self.subTest(reply=reply):
                self.setUp()
                self.cfg['source']['eos_ids'] = [33]
                self.evaluate('TALE', [reply, b'4!'])
                request = dict(self.session.requests[0], ids=list(reply), limit=256)
                self.session.reset_mock()
                self.session.requests = []
                self.question['replay_estimate'] = request
                result = self.evaluate('TALE', [b'4!'])
                self.assertEqual(self.session.generate.call_count, 1)
                self.assertEqual(result['G_estimate'], len(reply))
                self.assertEqual(result['estimated_budget'], expected)
                self.assertTrue(self.session.requests[0]['reused'])
                self.assertIn(f'less than {expected} tokens'.encode(), bytes(self.session.requests[1]['prompt_ids']))
                request['prompt_ids'] = []
                with self.assertRaisesRegex(ValueError, 'prompt'):
                    self.evaluate('TALE', [])

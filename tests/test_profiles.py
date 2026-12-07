import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from runner.cli import ROOT, check_model, load, write
from runner.profiles import MODELS, protocol, resolve_runtime


class ProfilesTest(unittest.TestCase):
    def test_profiles_and_output_isolation(self):
        paths = set()
        for model, profile in MODELS.items():
            rt = resolve_runtime(dict(revision=profile['revision'],output_dir='runs'),model)
            paths.add(rt['output_dir'])
            cfg = protocol(rt)
            self.assertEqual(cfg['training']['hidden_dimension'], profile['hidden_size'])
            self.assertEqual(cfg['model'], profile['repo'])
            self.assertEqual(cfg['source'], load(ROOT/'configs/protocol.json')['source'])
        self.assertEqual(paths, {'runs/qwen3-4b','runs/qwen3-8b','runs/qwen3-14b'})
        with self.assertRaisesRegex(ValueError, 'Expected'):
            resolve_runtime(dict(revision=MODELS['qwen3-8b']['revision'], output_dir='runs'), 'qwen3-14b')
        self.assertEqual(protocol({}), load(ROOT/'configs/protocol.json'))

    def test_worker_rejects_cross_model_and_template(self):
        cfg = protocol(dict(model_profile='qwen3-14b',revision=MODELS['qwen3-14b']['revision']))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            model = dict(model_type='qwen3',hidden_size=4096,num_hidden_layers=36)
            write(path/'config.json',model)
            with self.assertRaisesRegex(ValueError,'Architecture'):
                check_model(path,cfg,Mock())
            model.update(hidden_size=5120,num_hidden_layers=40)
            write(path/'config.json',model)
            with self.assertRaisesRegex(ValueError,'template'):
                check_model(path,cfg,Mock(chat_template='incorrect'))

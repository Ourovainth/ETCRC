import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from runner.paper_environment import ASSETS_FILE, data_location, native_bf16_capability
from runner import paper_campaign as campaign


class ExternalSetup(unittest.TestCase):
    def test_data_resolution_on_cpu_worker_and_coordinator(self):
        with TemporaryDirectory() as td, patch.dict(os.environ, {'ETCRC_DATA_DIR':''}):
            root=Path(td)
            configs=root/'configs'; configs.mkdir()
            rt=configs/'runtime.paper.qwen3-8b.local.json'
            rt.write_text(json.dumps({'data_dir':'per-model'}))
            (configs/ASSETS_FILE).write_text(json.dumps({'data_dir':'shared'}))
            self.assertEqual(data_location(root=root),root/'shared')
            self.assertEqual(data_location(root=root,runtime_path=rt),root/'per-model')
            self.assertEqual(data_location(root=root,runtime={'data_dir':'per-model'}),root/'per-model')
            with patch.dict(os.environ,{'ETCRC_DATA_DIR':str(root/'env')}):
                self.assertEqual(data_location(None,root=root,runtime_path=rt),root/'env')
                self.assertEqual(data_location(root/'explicit',root=root,runtime_path=rt),root/'explicit')

    def test_split_commands_read_custom_panels_without_model_or_gpu(self):
        with TemporaryDirectory() as td, patch.dict(os.environ, {'ETCRC_DATA_DIR':''}):
            root=Path(td); configs=root/'configs'; configs.mkdir()
            (configs/ASSETS_FILE).write_text(json.dumps({'data_dir':str(root/'real-panels')}))
            rt=configs/'runtime.paper.qwen3-8b.local.json'
            rt.write_text(json.dumps({'data_dir':str(root/'real-panels')}))
            for cmd in ('fit','select','report'):
                a=campaign.options().parse_args([cmd,'--runtime',str(rt),'--workspace',td]+([] if cmd=='report' else ['--model','qwen3-8b']))
                with patch.object(campaign,'panels',side_effect=RuntimeError('stop after locating panels')) as panel, patch.object(campaign,'preflight',side_effect=AssertionError('unexpected GPU preflight')):
                    with self.assertRaisesRegex(RuntimeError,'stop after locating panels'):
                        campaign.run(a)
                    self.assertEqual(panel.call_args.args[0],root/'real-panels')

    def test_resume_after_collection_or_fit_skips_work_and_reaches_validation(self):
        from contextlib import ExitStack
        from runner.paper_store import campaign_root,matrix_path,resolve_config
        for existing_fit in (False,True):
            with self.subTest(existing_fit=existing_fit), TemporaryDirectory() as td, ExitStack() as mocks:
                a=campaign.options().parse_args(['tree','--model','qwen3-8b','--workspace',td])
                root=campaign_root(a.workspace,a.campaign)
                row=resolve_config(a.model,'tree')
                col=matrix_path(root,row['train_archive'])
                for i in range(2):
                    q=col/f'{i:04d}'/'result.json';q.parent.mkdir(parents=True);q.touch()
                if existing_fit:
                    fit_seal=campaign.controller(root,row)/'fit'/'models.json'
                    fit_seal.parent.mkdir(parents=True);fit_seal.touch()
                mocks.enter_context(patch.object(campaign,'runtime',return_value={'revision':'fixture'}))
                mocks.enter_context(patch.object(campaign,'preflight'))
                mocks.enter_context(patch.object(campaign,'panels',return_value=([{'question_id':'a'},{'question_id':'b'}],[],[])))
                mocks.enter_context(patch('runner.paper_tree.collect',side_effect=AssertionError('unexpected rescan')))
                fit=mocks.enter_context(patch('runner.paper_tree.fit'))
                validate=mocks.enter_context(patch.object(campaign,'generate_cells',side_effect=RuntimeError('validation reached')))
                with self.assertRaisesRegex(RuntimeError,'validation reached'):
                    campaign.run(a)
                self.assertEqual(fit.call_count,0 if existing_fit else 1)
                self.assertTrue(validate.call_args.kwargs['validation'])

    def test_native_bf16_on_the_assigned_device(self):
        self.assertEqual(native_bf16_capability('12.0'),'12.0')
        self.assertEqual(native_bf16_capability('8.0'),'8.0')
        for cap in ('7.5','N/A'):
            with self.assertRaises(ValueError):
                native_bf16_capability(cap)
        run=Mock(return_value=SimpleNamespace(stdout='2, GPU-abc, T4, 550, 16000 MiB, 7.5\n'))
        with patch.object(campaign.subprocess,'run',run):
            with self.assertRaisesRegex(ValueError,'SM75'):
                campaign.environment({'gpu':'2','gpu_memory_utilization':.5})
            self.assertIn('2',run.call_args.args[0])
            self.assertIn('compute_cap',run.call_args.args[0][3])
            run.return_value.stdout='3, GPU-def, A100, 550, 81000 MiB, 8.0\n'
            result=campaign.environment({'gpu':'GPU-def','gpu_memory_utilization':.5})
            self.assertIn('GPU-def',run.call_args.args[0])
            self.assertEqual(result['gpu_index'],3)
            self.assertEqual(result['compute_capability'],'8.0')
            self.assertEqual(result['gpu'],'GPU-def, A100, 550, 81000 MiB')

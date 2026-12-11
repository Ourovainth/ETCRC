import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from runner.profiles import ROOT

spec=importlib.util.spec_from_file_location('paper_setup',ROOT/'scripts/prepare_paper.py')
assets=importlib.util.module_from_spec(spec)
spec.loader.exec_module(assets)


class SetupTest(unittest.TestCase):
    def test_verified_shards_reject_mismatched_tensor_index_and_corruption(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            weights={}
            index={}
            for i in range(2):
                name=f'model-{i}.safetensors'
                tensor='t'+str(i)
                header=json.dumps({tensor:{'shape':[1],'dtype':'U8','data_offsets':[0,1]}}).encode()
                (root/name).write_bytes(len(header).to_bytes(8,'little')+header+b'x')
                weights[name]=assets.checksum(root/name)
                index[tensor]=name
            cfg=dict(model_type='toy',hidden_size=8,num_hidden_layers=1,bos_token_id=1)
            (root/'config.json').write_text(json.dumps(cfg))
            (root/'tokenizer.json').write_text('{}')
            profile=dict(repo='toy',revision='x',metadata_sha256={'config.json':assets.checksum(root/'config.json')},
                         tokenizer_sha256=assets.checksum(root/'tokenizer.json'),weight_sha256=weights,
                         model_type='toy',layers=1,hidden_size=8,bos_token_id=1)
            path=root/'model.safetensors.index.json'
            path.write_text(json.dumps({'weight_map':index}))
            assets.check_snapshot(root,profile)
            path.write_text(json.dumps({'weight_map':{'t0':index['t1'],'t1':index['t0']}}))
            with self.assertRaisesRegex(ValueError,'index differs'): assets.check_snapshot(root,profile)
            (root/index['t0']).write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'frozen asset'): assets.check_snapshot(root,profile)

    def test_offline_missing_asset_never_downloads(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'asset'
            with self.assertRaisesRegex(ValueError,'Missing'): assets.obtain(p,'invalid://',hashlib.sha256(b'').hexdigest(),True)
            self.assertFalse(p.exists())

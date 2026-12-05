import json
import tempfile
import unittest
from pathlib import Path
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM
from treecore.main_tree import MainTreeDecoder,QuestionTree


class Tokenizer:
    def decode(self,ids,**kw):
        return ''.join('Wait' if t==0 else str(t) for t in ids)


class CollectionTest(unittest.TestCase):
    def test_forced_close_and_replayed_tree(self):
        torch.manual_seed(1)
        cfg=Qwen3Config(vocab_size=12,hidden_size=16,intermediate_size=32,num_hidden_layers=1,
                        num_attention_heads=2,num_key_value_heads=1,head_dim=8,tie_word_embeddings=False)
        cfg._attn_implementation='eager'
        model=Qwen3ForCausalLM(cfg).eval()
        with torch.no_grad():model.lm_head.weight.zero_()
        protocol=dict(trigger_ids=[0],close_think_id=5,eos_ids=[9],think_ratio=.6)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=root/'q'
            dec=MainTreeDecoder(root,model,Tokenizer(),protocol,lambda *a:None,device='cpu',budget=10)
            q=dict(question_id='test',group_id='test',partition='train',difficulty_level=1,reference='1',prompt_token_ids=[2,3])
            result=QuestionTree(root,q,folder,dec).collect()
            self.assertGreater(result['edges'],0)
            v=json.loads((folder/'view.json').read_text())
            self.assertTrue(v['q_labels'] and v['v_labels'] and v['paths'])
            for c in v['carriers'].values():
                self.assertEqual(c['token_ids'][6],5)
                self.assertTrue(all(e['step']<6 for e in c['events']))
                if c['action']=='Suppress':self.assertEqual(c['token_ids'][c['fork_step']],1)

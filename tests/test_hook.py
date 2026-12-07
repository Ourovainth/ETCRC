import json
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch
from runner.cli import ROOT

os.environ.setdefault('ETCRC_PROTOCOL',(ROOT/'configs/protocol.json').read_text())
from runner.hook import AMCControls,CFG

class FakeWorker(AMCControls):
    def __init__(self):
        self.model=SimpleNamespace(compute_logits=lambda x:x.clone())
    def get_model(self):
        return self.model

class ControlsTest(unittest.TestCase):
    def test_closure_priority_and_resume(self):
        with patch.dict(CFG,formal_main_budget=5,think_ratio=.6,source={'close_think_id':3,'eos_ids':[4]}),patch('runner.hook.SR',[0]):
            for method,expected in [('TALE',[0,0,0,3,0]),('NoThinking',[0,0,0,0,0]),('VanillaRatio06',[0,0,0,3,0]),('FullHiddenLinearTree',[1,1,1,3,0])]:
                worker=FakeWorker()
                worker.tree_actor=unittest.mock.Mock()
                worker.tree_actor.predict.return_value=1.0
                worker.amc_begin(method,'toy',0,None,{}, {})
                for _ in range(5):worker.model.compute_logits(torch.tensor([[5.,4.,3.,2.,1.]]))
                self.assertEqual(worker.amc_end()['tokens'],expected)

    def test_full_hidden_actor_receives_precommit_state_and_tie_allows(self):
        hidden=torch.tensor([[5.,4.,3.,2.,1.]])
        worker=FakeWorker()
        actor=unittest.mock.Mock()
        worker.tree_actor=actor
        actor.predict.side_effect=[.5,.51]
        with patch.dict(CFG,source={'close_think_id':3,'eos_ids':[4]}),patch('runner.hook.SR',[0,1]):
            worker.amc_begin('FullHiddenLinearTree','toy',0,None,{}, {})
            for _ in range(2):
                worker.model.compute_logits(hidden)
            self.assertEqual(worker.amc_end()['tokens'],[0,2])
        for (state,),kwargs in actor.predict.call_args_list:
            torch.testing.assert_close(torch.from_numpy(state),hidden[0])

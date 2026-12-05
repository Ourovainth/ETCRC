from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from runner.policy import (Actor,NUMERIC,PolicyNetwork,fit_preprocessing,path_probabilities)
from runner.cli import ROOT,load


class TreePolicyTest(unittest.TestCase):
    def test_pca_actor_matches_training_and_gradients(self):
        rng=np.random.default_rng(3)
        hidden=rng.normal(size=(48,64));cheap=rng.normal(size=(48,19))
        cheap[:,15:]=[1,0,0,0]
        x,prep=fit_preprocessing(hidden,cheap,np.arange(40),['train'],5)
        np.testing.assert_allclose(prep['mean'],hidden[:40].mean(0))
        net=PolicyNetwork(52,[32,16]);t=torch.from_numpy(np.column_stack([x,np.zeros(len(x))]).astype('float32'))
        logits=net(t)
        indices=torch.tensor([[0,1],[0,1],[0,2],[0,2]])
        actions=torch.tensor([[False,False],[False,True],[True,False],[True,True]])
        mass=path_probabilities(logits,indices,actions,torch.ones_like(actions))
        self.assertAlmostEqual(mass.sum().item(),1,places=6)
        loss=-(mass@torch.tensor([0.,1.,.2,.8]));loss.backward()
        self.assertGreater(sum(p.grad.abs().sum().item() for p in net.parameters()),0)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'s.pt';np.savez(path.parent/'prep.npz',**prep)
            torch.save(dict(weights=net.state_dict(),widths=[32,16]),path)
            actual=Actor(path).predict(hidden[0],dict(zip(NUMERIC,cheap[0])),{},'wait')
            self.assertAlmostEqual(actual,logits[0].sigmoid().item(),places=6)

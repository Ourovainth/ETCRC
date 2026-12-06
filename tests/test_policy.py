from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from runner.policy import (Actor,fit_preprocessing,path_probabilities)
from runner.cli import ROOT,load


class TreePolicyTest(unittest.TestCase):
    def test_full_hidden_actor_matches_training_and_gradients(self):
        rng=np.random.default_rng(3)
        hidden=rng.normal(size=(48,4096));hidden[:,0]=1.
        x,prep=fit_preprocessing(hidden[:40],['train'])
        np.testing.assert_allclose(prep['mean'],hidden[:40].mean(0))
        self.assertEqual(prep['scale'][0],1.)
        net=torch.nn.Linear(4096,1)
        logits=net(torch.from_numpy(x)).flatten()
        indices=torch.tensor([[0,1],[0,1],[0,2],[0,2]])
        actions=torch.tensor([[False,False],[False,True],[True,False],[True,True]])
        mass=path_probabilities(logits,indices,actions,torch.ones_like(actions))
        self.assertAlmostEqual(mass.sum().item(),1,places=6)
        loss=-(mass@torch.tensor([0.,1.,.2,.8]));loss.backward()
        self.assertGreater(sum(p.grad.abs().sum().item() for p in net.parameters()),0)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'s.pt';np.savez(path.parent/'prep.npz',**prep)
            torch.save(dict(weights=net.state_dict(),dimension=4096,method='FullHiddenLinearTree'),path)
            actual=Actor(path).predict(hidden[0])
            self.assertAlmostEqual(actual,logits[0].sigmoid().item(),places=6)

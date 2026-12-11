"""Match each row of the continuous worker against an independent serial controller."""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import torch

from runner.batch_policy import PolicyWorker
from runner.cli import ROOT

os.environ.setdefault("ETCRC_PROTOCOL", (ROOT / "configs/protocol.json").read_text())
from runner.hook import AMCControls, CFG


class PolicyBatchTest(unittest.TestCase):
    def test_serial_equivalence_with_prefill_reordering_and_closure(self):
        with tempfile.TemporaryDirectory() as tmp:
            ck = Path(tmp) / "test.pt"
            dim = 2560
            net = torch.nn.Linear(dim, 1)
            with torch.no_grad():
                net.weight.zero_()
                net.weight[0, 0] = 2
                net.bias.zero_()
            torch.save(
                dict(
                    method="FullHiddenLinearTree",
                    dimension=dim,
                    weights=net.state_dict(),
                ),
                ck,
            )
            np.savez(ck.parent / "prep.npz", mean=np.ones(dim), scale=np.full(dim, 2.0))
            source = dict(trigger_ids=[0, 1], close_think_id=3, eos_ids=[4])
            with (
                patch.dict(os.environ, ETCRC_CHECKPOINT=str(ck)),
                patch.dict(CFG, source=source, formal_main_budget=5, think_ratio=0.6),
                patch("runner.hook.SR", [0, 1]),
            ):
                self.check_workers(dim)

    def check_workers(self, dim):
        def make(worker):
            m = NS()
            m.compute_logits = lambda h: m.scores.clone()
            worker.get_model = lambda: m
            return worker, m

        keys = ("allow", "suppress", "tie")
        states = {
            k: torch.full((dim,), v, dtype=torch.bfloat16)
            for k, v in zip(keys, (-1.0, 3.0, 1.0))
        }
        serial = {k: make(AMCControls()) for k in keys}
        for k, (w, _) in serial.items():
            w.amc_begin("FullHiddenLinearTree", k, 0, None, {}, {})
        w, m = make(PolicyWorker())
        w.install_policy(CFG)
        w.model_runner = NS(input_batch=NS(), seq_lens=NS(), requests={})
        steps = dict.fromkeys(keys, 0)
        for t in range(6):
            order = keys[t % 3 :] + keys[: t % 3]
            w.model_runner.input_batch.req_ids = order
            lens = []
            scores = torch.tensor([[5.0, 4.0, 3.0, 2.0, 1.0]] * 3)
            for i, k in enumerate(order):
                step = steps[k]
                length = 7 + step
                lens.append(3 if t == 0 and k == "suppress" else length)
                w.model_runner.requests[k] = NS(num_prompt_tokens=7, num_tokens=length)
                if (k, step) == ("suppress", 1):
                    scores[i, 3] = 7  # natural close
                if (k, step) == ("tie", 3):
                    scores[i, 4] = 7  # EOS at forced-close boundary
            w.model_runner.seq_lens.np = lens
            m.scores = scores
            got = m.compute_logits(torch.stack([states[k] for k in order]))
            for i, k in enumerate(order):
                if lens[i] < 7 + steps[k]:
                    self.assertTrue(torch.equal(got[i], scores[i]))
                    self.assertNotIn(k, w.policy_states)
                    continue
                _, ref = serial[k]
                ref.scores = scores[i : i + 1]
                self.assertTrue(
                    torch.equal(got[i], ref.compute_logits(states[k][None])[0])
                )
                steps[k] += 1
        for k in keys:
            trace = w.take_policy_trace(k)
            self.assertEqual(trace, serial[k][0].amc_end())
            if k == "suppress":
                self.assertEqual(trace["tokens"][:3], [2, 3, 0])
            elif k == "allow":
                self.assertEqual(trace["tokens"][:5], [0, 0, 0, 3, 0])
            else:
                self.assertEqual(trace["events"][0]["p_S"], 0.5)
                self.assertEqual(trace["tokens"][3], 4)
        self.assertEqual(w.policy_states, {})

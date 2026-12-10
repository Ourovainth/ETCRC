import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as N
from unittest.mock import Mock

import torch

from runner.batched_baselines import dispatch, ordinary
from runner.carrier_hook import CarrierControls


class BatchedExecutionTest(unittest.TestCase):
    @torch.inference_mode()
    def test_reordered_carriers_and_partial_prefill(self):
        head = torch.nn.Linear(6, 6, bias=False)
        head.weight.copy_(torch.eye(6))
        model = N(lm_head=head, compute_logits=lambda h: head(h))
        worker = CarrierControls()
        worker.get_model = lambda: model
        with tempfile.TemporaryDirectory() as tmp:
            cfg = dict(
                source=dict(trigger_ids=[2], eos_ids=[5], close_think_id=4),
                formal_main_budget=4,
                think_ratio=0.5,
            )
            worker.install_carriers(tmp, cfg)

            def request(key, offset):
                spec = dict(
                    folder=str(Path(tmp) / key),
                    offset=offset,
                    history=[],
                    closed=False,
                    prompt_length=1,
                )
                return N(
                    num_tokens=1,
                    prompt_token_ids=[0],
                    sampling_params=N(extra_args=dict(carrier=spec)),
                )

            a, b = request("a", 0), request("b", 2)
            runner = N(
                input_batch=N(req_ids=["a", "b"]),
                requests=dict(a=a, b=b),
                seq_lens=N(np=[0, 1]),
            )
            worker.model_runner = runner
            logits = torch.eye(6)[[2, 2]]
            self.assertEqual(model.compute_logits(logits).argmax(1).tolist(), [2, 4])
            self.assertNotIn("a", worker.carrier_states)
            runner.input_batch.req_ids = ["b", "a"]
            runner.seq_lens.np = [2, 1]
            b.num_tokens = 2
            self.assertEqual(model.compute_logits(logits).argmax(1).tolist(), [2, 2])
            _, b_events = worker.pop_carrier("b")
            _, a_events = worker.pop_carrier("a")
            self.assertFalse(b_events)
            self.assertEqual(a_events[0]["observation"]["prediction_input_position"], 0)

    def test_baseline_batch_ownership_and_control_scope(self):
        def item(i, probe=0, gate=None):
            return (
                Mock(),
                ("CGRS", str(i), probe, gate, {"probe": i}, {}),
                dict(prompt_token_ids=[i]),
                object(),
            )

        def generate(prompts, params, use_tqdm):
            return [
                N(
                    prompt_token_ids=p["prompt_token_ids"],
                    outputs=[
                        N(
                            token_ids=p["prompt_token_ids"],
                            finish_reason="length",
                            stop_reason=None,
                        )
                    ],
                    num_cached_tokens=0,
                )
                for p in prompts
            ]

        engine = Mock()
        engine.generate.side_effect = generate
        group = [item(4), item(9)]
        dispatch(engine, group)
        engine.collective_rpc.assert_not_called()
        for pipe, control, prompt, _ in group:
            ids, _, _, info, _ = pipe.send.call_args.args[0]
            self.assertEqual(ids, prompt["prompt_token_ids"])
            self.assertEqual(info["snapshots"], control[4])
        for task in (item(6, probe=3), item(8, gate=0.0)):
            self.assertFalse(ordinary(task[1]))
            engine.collective_rpc.return_value = [dict(rows=["row"])]
            dispatch(engine, [task])
            self.assertEqual(task[0].send.call_args.args[0][3]["rows"], ["row"])
            self.assertEqual(
                engine.collective_rpc.call_args_list[-2].args, ("amc_begin",)
            )

"""Capture aligned head inputs for independent greedy carriers in vLLM V1, TP=1."""

from pathlib import Path
from types import SimpleNamespace

import torch

from treecore.main_tree import MainTreeDecoder


class CarrierControls:
    def finish_paper_prefill(self):
        self.paper_accepting=False
        return not self.paper_prefills

    def take_paper_prefill(self,tag):
        return self.paper_prefills.pop(tag)

    def install_carriers(self, project, cfg):
        self.paper_accepting=True
        self.paper_prefills = {}
        self.carrier_states = {}
        decoder = MainTreeDecoder(
            Path(project),
            None,
            None,
            cfg["source"],
            None,
            budget=cfg["formal_main_budget"],
        )
        model = self.get_model()
        original = model.compute_logits
        ratio = cfg["think_ratio"]
        boundary = None if ratio is None else int(decoder.budget * ratio)
        compact = cfg["source"].get("paper_capture", False)
        self.checked_head = False

        def compute(hidden, *args, **kwargs):
            logits = original(hidden, *args, **kwargs)
            runner = self.model_runner
            requests = runner.input_batch.req_ids
            assert len(requests) == len(logits) == len(hidden)
            if compact and self.paper_accepting:
                from .paper_prefill import capture
                if capture(self,model,hidden,logits):return logits
            if compact:
                from .paper_numerics import check_raw_logits
                check_raw_logits(logits)
                # Ordinary greedy tokens only need the committed ID. Event scores travel
                # with the compact observation after the on-device full-vocabulary reduction.
                tops = logits.argmax(dim=1).tolist()
                scores = [None] * len(tops)
            else:
                values, ids = logits.max(dim=1)
                tops, scores = ids.tolist(), values.tolist()
            for i, rid in enumerate(requests):
                request = runner.requests[rid]
                if runner.seq_lens.np[i] < request.num_tokens:
                    continue
                spec = request.sampling_params.extra_args["carrier"]
                key = spec.get("call_key", rid)
                if key not in self.carrier_states:
                    self.carrier_states[key] = dict(
                        trace=[],
                        events=[],
                        history=list(spec["history"]),
                        closed=spec["closed"],
                    )
                state = self.carrier_states[key]
                step = spec["offset"] + len(state["trace"])
                assert request.num_tokens == len(request.prompt_token_ids) + len(
                    state["trace"]
                )
                top, score = tops[i], scores[i]
                close = (
                    not state["closed"]
                    and step == boundary
                    and top not in decoder.eos | {decoder.close}
                )
                chosen = decoder.close if close else top
                chosen_score = float(logits[i, chosen]) if close else score
                legal = not close and not state["closed"] and top in decoder.sr
                if legal and spec.get("capture", True):
                    if not self.checked_head:
                        # Independent head projection on the same pre-commit normalized hidden.
                        projected = torch.nn.functional.linear(
                            hidden[i], model.lm_head.weight
                        )
                        torch.testing.assert_close(
                            projected[: logits.shape[1]].float(),
                            logits[i].float(),
                            atol=0.25,
                            rtol=0.02,
                        )
                        self.checked_head = True
                    tap = SimpleNamespace(
                        norm_h=hidden[i], head_h=hidden[i], head_logits=logits[i]
                    )
                    folder = (
                        Path(spec["folder"]) / "events" / f"{len(state['history']):06d}"
                    )
                    decision = dict(candidate_token_id=top, candidate_raw_logit=score)
                    obs = decoder.capture(
                        folder,
                        logits[i],
                        tap,
                        step,
                        spec["prompt_length"],
                        state["history"],
                        decision,
                    )
                    if compact:
                        score=chosen_score=obs['logit_features']['candidate_raw_logit']
                    state["history"].append(dict(step=step, candidate_token_id=top))
                    state["events"].append(
                        dict(step=step, candidate_token_id=top, observation=obs)
                    )
                if close:
                    logits[i].fill_(-float("inf"))
                    logits[i, chosen] = 0
                state["closed"] |= chosen == decoder.close
                state["trace"].append((top, score, chosen, chosen_score, close, legal))
            return logits

        model.compute_logits = compute

    def carrier_device_info(self):
        return dict(name=torch.cuda.get_device_name(),total_vram=torch.cuda.get_device_properties(0).total_memory,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())

    def pop_carrier(self, rid):
        state = self.carrier_states.pop(rid)
        return state["trace"], state["events"]

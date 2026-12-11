"""Continuous vLLM evaluation of the frozen no-h controller, with per-request traces."""

import os
import time
from contextlib import ExitStack

from .cli import encode, write


class PolicyWorker:
    def install_policy(self, cfg):
        from .policy import Actor

        actor = Actor(os.environ["ETCRC_CHECKPOINT"])
        self.policy_states = {}
        model = self.get_model()
        compute_logits = model.compute_logits
        triggers = cfg["source"]["trigger_ids"]
        close = cfg["source"]["close_think_id"]
        endings = {*cfg["source"]["eos_ids"], close}
        boundary = int(cfg["formal_main_budget"] * cfg["think_ratio"])

        def compute(hidden, *args, **kwargs):
            logits = compute_logits(hidden, *args, **kwargs)
            runner = self.model_runner
            req_ids = runner.input_batch.req_ids
            assert len(req_ids) == len(hidden) == len(logits)
            candidates = logits.argmax(dim=-1).tolist()
            for i, rid in enumerate(req_ids):
                req = runner.requests[rid]
                if runner.seq_lens.np[i] < req.num_tokens:
                    continue
                state = self.policy_states.setdefault(
                    rid, {"tokens": [], "events": [], "closed": False}
                )
                step = len(state["tokens"])
                assert req.num_tokens == req.num_prompt_tokens + step
                top = candidates[i]
                token = top
                if not state["closed"]:
                    if step == boundary and top not in endings:
                        token = close
                        logits[i].fill_(-float("inf"))
                        logits[i, close] = 0
                        state["events"].append(
                            dict(step=step, original_top=top, forced_close=True)
                        )
                    elif top in triggers:
                        probability = actor.predict(hidden[i].float().cpu().numpy())
                        suppress = probability > 0.5
                        if suppress:
                            logits[i, triggers] = -float("inf")
                            token = int(logits[i].argmax())
                        state["events"].append(
                            dict(
                                step=step,
                                candidate=top,
                                p_S=probability,
                                suppress=suppress,
                            )
                        )
                state["closed"] |= token == close
                state["tokens"].append(token)
            return logits

        model.compute_logits = compute

    def take_policy_trace(self, rid):
        state = self.policy_states.pop(rid)
        return dict(
            tokens=state["tokens"], events=state["events"], rows=[], snapshots={}
        )


class CompletedRequest:
    """Feed the committed generation to the existing Session and paper result writer."""

    def __init__(self, answer, trace):
        self.answer = answer
        self.trace = trace

    def collective_rpc(self, name, args=None):
        if name == "amc_begin":
            assert args[0] == "FullHiddenLinearTree" and args[2:4] == (0, None)
            return
        assert name == "amc_end"
        return [self.trace]

    def generate(self, prompts, params, use_tqdm=False):
        assert (
            len(prompts) == 1
            and prompts[0]["prompt_token_ids"] == self.answer.prompt_token_ids
        )
        return [self.answer]


def run(rt, cfg, chosen, out, tok, size=8):
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from .cli import locked
    from .paper import evaluate

    method = "FullHiddenLinearTree"
    budget = cfg["formal_main_budget"]
    engine = LLM(
        model=rt["model_path"],
        dtype="bfloat16",
        max_model_len=cfg["context"],
        tensor_parallel_size=1,
        max_num_seqs=size,
        enable_chunked_prefill=True,
        max_num_batched_tokens=2048,
        enable_prefix_caching=True,
        enforce_eager=True,
        gpu_memory_utilization=rt["gpu_memory_utilization"],
        seed=cfg["seed"],
        generation_config="vllm",
        worker_extension_cls="runner.batch_policy.PolicyWorker",
    )
    engine.collective_rpc("install_policy", args=(cfg,))
    params = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        max_tokens=budget,
        stop_token_ids=cfg["source"]["eos_ids"],
        skip_special_tokens=False,
        spaces_between_special_tokens=False,
        output_kind=RequestOutputKind.FINAL_ONLY,
    )
    jobs = iter(chosen)
    pending = {}
    began = time.monotonic()
    tokens = 0
    count = 0
    with ExitStack() as cleanup:

        def fill():
            for i, q in jobs:
                dest = out / f"{i:04}"
                dest.mkdir(exist_ok=True)
                if (dest / "result.json").exists():
                    continue
                guard = ExitStack()
                cleanup.callback(guard.close)
                guard.enter_context(locked(dest / "task.lock"))
                if (dest / "result.json").exists():
                    guard.close()
                    continue
                ids = encode(tok, cfg, q["question"])
                rid = str(i)
                attempt = dest / f"attempt-{time.time_ns()}"
                attempt.mkdir()
                engine.llm_engine.add_request(rid, dict(prompt_token_ids=ids), params)
                pending[rid] = (
                    dict(q, qid=q["question_id"], prompt=ids),
                    dest,
                    attempt,
                    guard,
                    time.monotonic(),
                )
                break

        for _ in range(size):
            fill()
        print("Policy batch active", len(pending), "max", size, flush=True)
        while pending:
            for answer in engine.llm_engine.step():
                if not answer.finished:
                    continue
                rid = answer.request_id
                q, dest, attempt, guard, start = pending.pop(rid)
                trace = engine.collective_rpc("take_policy_trace", args=(rid,))[0]
                replay = CompletedRequest(answer, trace)
                result = evaluate(replay, tok, method, q, attempt)
                result["visible"] = tok.decode(
                    tok.encode(result["text"], add_special_tokens=False),
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
                result.update(
                    seconds=time.monotonic() - start,
                    attempt=attempt.name,
                    execution_version="policy_continuous_v1",
                    max_num_seqs=size,
                )
                write(dest / "result.json", result)
                count += 1
                tokens += result["G_main"]
                print(
                    "Policy committed",
                    rid,
                    "total",
                    count,
                    "sealed tok/s",
                    round(tokens / (time.monotonic() - began), 1),
                    flush=True,
                )
                guard.close()
                fill()

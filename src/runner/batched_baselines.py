"""Isolated author state machines, one resident engine; batch only ordinary greedy requests."""

import multiprocessing as mp
from pathlib import Path
import time
from types import SimpleNamespace
from runner.cli import check_model, encode, load, locked, write

VERSION = "vllm_apc_native_main_v1"


class Endpoint:
    def __init__(self, pipe):
        self.pipe = pipe
        self.audit = []

    def collective_rpc(self, name, args=None):
        if name == "amc_begin":
            self.control = args
            return
        assert name == "amc_end"
        return [self.info]

    def generate(self, prompts, params, use_tqdm=False):
        self.pipe.send(("request", self.control, prompts[0], params))
        ids, reason, stop, self.info, cached = self.pipe.recv()
        self.audit.append(
            dict(
                input=len(prompts[0]["prompt_token_ids"]),
                cached=cached,
                native=ordinary(self.control),
            )
        )
        output = SimpleNamespace(token_ids=ids, finish_reason=reason, stop_reason=stop)
        return [
            SimpleNamespace(
                prompt_token_ids=prompts[0]["prompt_token_ids"], outputs=[output]
            )
        ]


def ordinary(control):
    method, _, probe, gate, _, _ = control
    return method in ("DEER", "CGRS") and not probe and gate is None


def client(pipe, rt, cfg, root):
    from transformers import AutoTokenizer
    from runner.paper import evaluate

    tok = AutoTokenizer.from_pretrained(rt["model_path"], local_files_only=True)
    check_model(Path(rt["model_path"]), cfg, tok)
    while True:
        task = pipe.recv()
        if task is None:
            return
        method, i, q = task
        dest = root / f"{i:04}"
        dest.mkdir(exist_ok=True)
        with locked(dest / "task.lock"):
            if not (dest / "result.json").exists():
                attempt = dest / f"attempt-{time.time_ns()}"
                attempt.mkdir()
                end = Endpoint(pipe)
                try:
                    r = evaluate(
                        end,
                        tok,
                        method,
                        dict(
                            q,
                            qid=q["question_id"],
                            prompt=encode(tok, cfg, q["question"]),
                        ),
                        attempt,
                    )
                except Exception:
                    import traceback

                    (attempt / "error.log").write_text(traceback.format_exc())
                    raise
                requests = load(attempt / "requests.json")
                assert len(requests) == len(end.audit)
                assert (
                    sum(len(x["ids"]) for x in requests if x["probe"]) == r["G_probe"]
                )
                assert 0 <= r["G_main"] <= cfg["formal_main_budget"]
                assert all(0 < len(x["ids"]) <= x["limit"] for x in requests)
                write(
                    attempt / "execution.json",
                    dict(
                        version=VERSION,
                        requests=end.audit,
                        native_token_accounting="committed outputs only",
                    ),
                )
                r["visible"] = tok.decode(
                    tok.encode(r["text"], add_special_tokens=False),
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
                write(
                    dest / "result.json",
                    dict(**r, attempt=attempt.name, execution_version=VERSION),
                )
        grade_input = load(dest / "result.json")
        pipe.send(("done", grade_input["G_main"], grade_input["G_probe"]))


def dispatch(engine, batch):
    plain = ordinary(batch[0][1])
    assert all(ordinary(x[1]) == plain for x in batch)
    if not plain:
        assert len(batch) == 1
        engine.collective_rpc("amc_begin", args=batch[0][1])
    try:
        answers = engine.generate(
            [x[2] for x in batch], [x[3] for x in batch], use_tqdm=False
        )
    finally:
        if not plain:
            info = engine.collective_rpc("amc_end")[0]
    assert len(answers) == len(batch)
    for (pipe, control, prompt, _), ans in zip(batch, answers):
        assert list(ans.prompt_token_ids) == prompt["prompt_token_ids"]
        out = ans.outputs[0]
        ids = list(out.token_ids)
        if plain:
            info = dict(tokens=ids, events=[], rows=[], snapshots=control[4])
        pipe.send(
            (ids, out.finish_reason, out.stop_reason, info, ans.num_cached_tokens)
        )


def run(method, rt, cfg, root, chosen, size):
    from vllm import LLM

    remaining = iter(
        (method, i, q)
        for i, q in chosen
        if not (root / f"{i:04}" / "result.json").exists()
    )
    engine = LLM(
        model=rt["model_path"],
        dtype=cfg["dtype"],
        max_model_len=cfg["context"],
        tensor_parallel_size=1,
        max_num_seqs=size,
        enable_chunked_prefill=True,
        max_num_batched_tokens=cfg["context"],
        enable_prefix_caching=True,
        enforce_eager=True,
        gpu_memory_utilization=rt["gpu_memory_utilization"],
        seed=cfg["seed"],
        generation_config="vllm",
        worker_extension_cls="runner.hook.AMCControls",
    )
    ctx = mp.get_context("spawn")
    clients = []
    active = {}

    def assign(pipe):
        task = next(remaining, None)
        if task is not None:
            pipe.send(task)
            active[pipe] = task[2]["question_id"]

    try:
        for _ in range(size):
            pipe, child = ctx.Pipe()
            worker = ctx.Process(
                target=client, args=(child, rt, cfg, root), daemon=True
            )
            worker.start()
            child.close()
            clients.append((pipe, worker))
            assign(pipe)
        while active:
            plain, controlled = [], []
            for pipe in list(active):
                msg = pipe.recv()
                if msg[0] == "done":
                    print(method, "committed", active.pop(pipe), flush=True)
                    assign(pipe)
                else:
                    _, control, prompt, params = msg
                    if control[:2] != (method, active[pipe]):
                        raise ValueError("Request ownership mismatch")
                    target = plain if ordinary(control) else controlled
                    target.append((pipe, control, prompt, params))
            if plain:
                dispatch(engine, plain)
            for item in controlled:
                dispatch(engine, [item])
    finally:
        for pipe, worker in clients:
            if worker.is_alive():
                worker.terminate()
            worker.join()
            pipe.close()

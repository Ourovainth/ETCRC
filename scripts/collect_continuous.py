"""Fill freed vLLM slots with the next complete carrier, preserving the K3 tree and CPU grader."""

import importlib.metadata
import sys
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.sampling_params import RequestOutputKind
from runner.cli import ROOT, check_model, digest, encode, load, locked, panel, write
from runner.carriers import CarrierDecoder, Missing
from runner.profiles import protocol
from treecore.main_tree import QuestionTree, family


def main():
    runtime = Path(sys.argv[1])
    rt = load(runtime)
    cfg = protocol(rt)
    indices = json.load(sys.stdin)
    weights = Path(rt["model_path"])
    out = ROOT / rt["output_dir"] / "collect"
    seal = load(out / "manifest.json")
    assert seal["protocol"] == cfg and seal["model_revision"] == rt["revision"]
    for name, key in [("config.json", "model_config"), ("tokenizer.json", "tokenizer")]:
        assert seal[key] == digest((weights / name).read_bytes())
    rows = panel("collect", ROOT / rt["data_dir"])
    todo = iter((i, rows[i]) for i in indices)
    tok = AutoTokenizer.from_pretrained(weights, local_files_only=True)
    check_model(weights, cfg, tok)
    packages = {
        name: importlib.metadata.version(name)
        for name in ("vllm", "torch", "transformers")
    }
    write(
        out / f"engine-{time.time_ns()}.json",
        dict(
            executor=seal["executor"],
            packages=packages,
            gpu=os.environ["CUDA_VISIBLE_DEVICES"],
            memory_utilization=rt["gpu_memory_utilization"],
            prefix_cache=True,
            max_num_batched_tokens=2048,
        ),
    )
    size = int(seal["executor"]["batch_size"])
    with ExitStack() as stack:
        science = subprocess.Popen(
            [
                os.environ["ETCRC_SCIENCE_PY"],
                str(ROOT / "scripts/carrier_science.py"),
                str(runtime),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        stack.callback(science.wait)
        stack.callback(science.terminate)
        frozen_ids = json.loads(science.stdout.readline())
        assert all(
            encode(tok, cfg, q["question"]) == frozen_ids[q["question_id"]]
            for q in rows
        )

        def grade(*args):
            science.stdin.write(json.dumps(args) + "\n")
            science.stdin.flush()
            return json.loads(science.stdout.readline())

        dec = CarrierDecoder(
            out,
            None,
            tok,
            {**cfg["source"], "think_ratio": cfg["think_ratio"]},
            None,
            device="cpu",
            budget=cfg["formal_main_budget"],
            grader=grade,
        )
        dec.finished = {}
        engine = LLM(
            model=str(weights),
            dtype="bfloat16",
            tensor_parallel_size=1,
            seed=cfg["seed"],
            max_model_len=cfg["context"],
            max_num_seqs=size,
            max_num_batched_tokens=2048,
            gpu_memory_utilization=rt["gpu_memory_utilization"],
            enable_prefix_caching=True,
            enable_chunked_prefill=True,
            enforce_eager=True,
            generation_config="vllm",
            worker_extension_cls="runner.carrier_hook.CarrierControls",
        )
        engine.collective_rpc("install_carriers", args=(str(out), cfg))

        def next_job():
            for i, q in todo:
                dest = out / f"{i:04}"
                dest.mkdir(exist_ok=True)
                if (dest / "result.json").exists():
                    continue
                guard = ExitStack()
                guard.enter_context(locked(dest / "task.lock"))
                if (dest / "result.json").exists():
                    guard.close()
                    continue
                stack.callback(guard.close)
                return SimpleNamespace(
                    q=dict(q, prompt_token_ids=frozen_ids[q["question_id"]]),
                    guard=guard,
                    dest=dest,
                    attempt=dest / f"attempt-{time.time_ns()}",
                )

        pending = {}

        def fill(job=None):
            while True:
                if job is None:
                    job = next_job()
                if job is None:
                    return
                try:
                    tree = QuestionTree(
                        out,
                        job.q,
                        job.attempt,
                        dec,
                        depth=cfg["collection"]["depth"],
                        root_seed=cfg["collection"]["root_seed"],
                    )
                    result = tree.collect()
                except Missing as missing:
                    row = dec.start(missing.args[0])
                    if dec.done(row):
                        dec.finish(row)
                        continue
                    history = [
                        dict(step=e["step"], candidate_token_id=e["candidate_token_id"])
                        for e in row.events
                    ]
                    spec = dict(
                        offset=len(row.ids),
                        prompt_length=len(row.prompt),
                        history=history,
                        closed=row.closed,
                        folder=str(row.folder),
                    )
                    params = SamplingParams(
                        temperature=0,
                        top_p=1,
                        max_tokens=dec.budget - len(row.ids),
                        stop_token_ids=cfg["source"]["eos_ids"],
                        detokenize=False,
                        output_kind=RequestOutputKind.FINAL_ONLY,
                        extra_args=dict(carrier=spec),
                    )
                    inp = row.prompt + row.ids
                    engine.llm_engine.add_request(
                        row.cid, dict(prompt_token_ids=inp), params
                    )
                    pending[row.cid] = (job, row, inp)
                    return
                write(
                    job.dest / "result.json", dict(**result, attempt=job.attempt.name)
                )
                print(
                    "sealed question",
                    job.dest.name,
                    result["scientific_new_tokens"],
                    flush=True,
                )
                for cid in tree.carriers:
                    dec.finished.pop(cid, None)
                job.guard.close()
                job = None

        start = last = time.monotonic()
        tokens = cached = carriers = steps = 0
        for _ in range(size):
            fill()
        while pending:
            answers = [a for a in engine.llm_engine.step() if a.finished]
            steps += 1
            for ans in answers:
                job, row, inp = pending.pop(ans.request_id)
                assert ans.prompt_token_ids == inp
                trace, events = engine.collective_rpc("pop_carrier", args=(row.cid,))[0]
                assert [t[2] for t in trace] == list(ans.outputs[0].token_ids)
                for top, val, token, score, close, legal in trace:
                    d = dict(
                        candidate_token_id=top,
                        committed_token_id=token,
                        candidate_is_trigger=top in dec.sr,
                        candidate_raw_logit=val,
                        committed_raw_logit=score,
                        requested_action="Allow",
                        effective_action="Allow",
                        fallback_reason=None,
                    )
                    if close:
                        d["forced_think_close"] = True
                    dec.commit(row, d, legal)
                for event in events:
                    row.events.append(
                        dict(
                            **event,
                            trigger_family=family(tok, event["candidate_token_id"]),
                        )
                    )
                assert dec.done(row)
                dec.finish(row)
                cached += ans.num_cached_tokens or 0
                tokens += len(trace)
                carriers += 1
                print(
                    "carrier",
                    row.cid,
                    "output",
                    len(trace),
                    "cached",
                    ans.num_cached_tokens,
                    flush=True,
                )
                fill(job)
            now = time.monotonic()
            if now - last > 30:
                print(
                    "vLLM carrier streams",
                    len(pending),
                    "steps",
                    steps,
                    "finished carriers",
                    carriers,
                    "committed new tok/s",
                    round(tokens / (now - start), 1),
                    "cached prefix tokens",
                    cached,
                    flush=True,
                )
                last = now


if __name__ == "__main__":
    main()

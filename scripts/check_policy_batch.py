"""Offline GPU smoke test using only a local Qwen3 tokenizer; no production weights are loaded."""

import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

from runner.batch_policy import run
from runner.cli import ROOT, load, panel


def write_fixture(folder, tok, cfg):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    trigger, eos = cfg["source"]["trigger_ids"][0], cfg["source"]["eos_ids"][0]
    model = Qwen3ForCausalLM(
        Qwen3Config(
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=1,
            num_attention_heads=1,
            num_key_value_heads=1,
            head_dim=128,
            vocab_size=len(tok),
            max_position_embeddings=cfg["context"],
            tie_word_embeddings=False,
            eos_token_id=eos,
        )
    ).to(dtype=torch.bfloat16)
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
        model.model.embed_tokens.weight[:, 0] = 1
        model.model.norm.weight.fill_(1)
        model.lm_head.weight[trigger, 0] = 2
        model.lm_head.weight[eos, 0] = 1
    model.save_pretrained(folder)
    tok.save_pretrained(folder)


def main(tokenizer_dir):
    from transformers import AutoTokenizer

    cfg = load(ROOT / "configs/protocol.json")
    os.environ.update(
        ETCRC_PROTOCOL=json.dumps(cfg), VLLM_WORKER_MULTIPROC_METHOD="spawn"
    )
    tok = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    width = 128
    test = panel("evaluation", ROOT / "data")
    rows = [
        (i, next(q for q in test if q["dataset"] == ds))
        for i, ds in enumerate(dict.fromkeys(q["dataset"] for q in test))
    ]
    assert len(rows) == 5
    val = [
        dict(q, dataset="math")
        for q in panel("collect", ROOT / "data")
        if q["partition"] == "validation"
    ]
    rows.extend(enumerate(val[:4], start=5))
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        write_fixture(root / "fixture", tok, cfg)
        rt = dict(model_path=str(root / "fixture"), gpu_memory_utilization=0.03)
        ck = root / "tiny.pt"
        os.environ["ETCRC_CHECKPOINT"] = str(ck)
        layer = torch.nn.Linear(width, 1)
        with torch.no_grad():
            layer.weight.zero_()
            layer.bias.fill_(1)
        torch.save(
            dict(
                dimension=width,
                weights=layer.state_dict(),
                method="FullHiddenLinearTree",
            ),
            ck,
        )
        np.savez(root / "prep.npz", mean=np.zeros(width), scale=np.ones(width))
        out = root / "output"
        out.mkdir()
        # One sealed question, eight new ones, plus one replacement after the first completion.
        sealed = out / "0009"
        sealed.mkdir()
        marker = b'{"existing":true}'
        (sealed / "result.json").write_bytes(marker)
        run(rt, cfg, [(9, val[4]), *rows], out, tok, size=8)
        assert (sealed / "result.json").read_bytes() == marker and len(
            list(sealed.iterdir())
        ) == 1
        for i, q in rows:
            dest = out / f"{i:04}"
            r = load(dest / "result.json")
            (req,) = load(dest / r["attempt"] / "requests.json")
            assert r["qid"] == q["question_id"] and r["termination"] == "EOS"
            assert r["G_probe"] == 0 and r["G_main"] == len(req["ids"]) == 1
            assert req["ids"][0] in cfg["source"]["eos_ids"]
            (event,) = req["events"]
            assert (
                event["candidate"] in cfg["source"]["trigger_ids"]
                and event["step"] == 0
                and event["suppress"]
            )
    print(
        "GPU policy smoke passed for all five panels, validation prompts, refill, and sealed output."
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))

"""Resume carriers by receipt and fork from the original precommit logits."""

from types import SimpleNamespace
import time
import json
import torch
import numpy as np

from treecore.main_tree import (
    MainTreeDecoder,
    immutable_json,
    file_sha,
    VERSION,
    ACTION,
    argmax_action,
)


class Missing(Exception):
    pass


class CarrierDecoder(MainTreeDecoder):
    def generate(self, question, folder, *, carrier_id, **kw):
        if carrier_id in self.finished:
            return self.finished[carrier_id]
        # Reuse completed carriers even if the enclosing question was interrupted.
        for receipt in folder.parents[2].glob(
            f"attempt-*/carriers/{carrier_id}/receipt.json"
        ):
            outcome = receipt.parent / "outcome.json"
            if file_sha(outcome) != json.loads(receipt.read_bytes())["sha256"]:
                raise ValueError("Historical carrier checksum mismatch")
            result = json.loads(outcome.read_bytes())
            assert (
                result["question_id"] == question["question_id"]
                and result["carrier_id"] == carrier_id
            )
            self.finished[carrier_id] = result
            return result
        raise Missing((question, folder, carrier_id, kw))

    def start(self, task):
        q, folder, cid, kw = task
        parent = kw.get("parent")
        step = kw.get("step", 0)
        folder.mkdir(parents=True)
        r = SimpleNamespace(
            q=q,
            folder=folder,
            cid=cid,
            parent=parent,
            step=step,
            prompt=q["prompt_token_ids"],
            ids=[],
            events=[],
            forced=[],
            closed=False,
            trace=[],
            start=time.monotonic(),
        )
        if parent:
            r.ids = parent["token_ids"][:step]
            r.events = [e for e in parent["events"] if e["step"] < step]
            e = next(e for e in parent["events"] if e["step"] == step)
            obs = kw["expected_capture"]
            assert e["observation"] == obs and self.close not in r.ids
            fp = self.project / obs["raw_logits"]["file"]
            assert file_sha(fp) == obs["raw_logits"]["sha256"]
            raw = torch.from_numpy(np.fromfile(fp, dtype="<f4"))
            d = argmax_action(raw, self.sr, "Suppress")
            assert (
                d["candidate_token_id"] == e["candidate_token_id"]
                and d["effective_action"] == "Suppress"
            )
            r.events.append(e)
            r.forced = [t for t in parent["forced_steps"] if t < step] + [step]
            self.commit(r, d, True)
        return r

    def commit(self, r, d, legal):
        r.trace.append(
            dict(
                offset=len(r.ids),
                legal_controller_event=legal,
                **d,
                protocol_version=VERSION,
                action_version=ACTION,
            )
        )
        token = d["committed_token_id"]
        r.ids.append(token)
        r.closed |= token == self.close

    def done(self, r):
        return len(r.ids) >= self.budget or bool(r.ids and r.ids[-1] in self.eos)

    def finish(self, r):
        text = self.tok.decode(
            r.ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        reason = "EOS" if r.ids[-1] in self.eos else "MAX_NEW_TOKENS"
        (r.folder / "completion.txt").write_text(text)
        with (r.folder / "tokens.jsonl").open("x") as f:
            for row in r.trace:
                f.write(json.dumps(row) + "\n")
        result = dict(
            carrier_id=r.cid,
            question_id=r.q["question_id"],
            group_id=r.q["group_id"],
            parent_carrier_id=r.parent["carrier_id"] if r.parent else None,
            fork_step=r.step,
            token_ids=r.ids,
            forced_steps=r.forced,
            events=r.events,
            grade=self.grader(text, r.q["reference"], reason),
            termination_reason=reason,
            total_generated_tokens=len(r.ids),
            new_tokens=len(r.trace),
            model_calls=len(r.trace) - int(bool(r.parent)),
            replay_calls=0,
            prefill_tokens=len(r.prompt) + r.step + int(bool(r.parent))
            if len(r.trace) > int(bool(r.parent))
            else 0,
            cache_sequence_length=len(r.prompt) + len(r.ids) - 1,
            cache_file=None,
            cache_sha256=None,
            storage_version="VLLM_CONTINUOUS_PARENT_LOGITS_V1",
            protocol_version=VERSION,
            action_version=ACTION,
            max_total_generated_tokens=self.budget,
            action="Suppress" if r.parent else "Allow",
            future_policy="GREEDY_VANILLA",
            active_seconds=time.monotonic() - r.start,
            directory=str(r.folder.relative_to(self.project)),
        )
        immutable_json(r.folder / "outcome.json", result)
        immutable_json(
            r.folder / "receipt.json", {"sha256": file_sha(r.folder / "outcome.json")}
        )
        self.finished[r.cid] = result

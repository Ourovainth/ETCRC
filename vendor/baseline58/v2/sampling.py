"""Torch CPU reference RNG/sampler; no CUDA/native-vLLM bitwise claim."""
import base64
import hashlib
import json
import math
import numpy as np
import torch


class Stream:
    def __init__(self, master, dataset, question, method, stream):
        identity = ["baseline58.cpu_adapter.v2", master, dataset, question, method, stream]
        raw = json.dumps(identity, ensure_ascii=False, separators=(",", ":")).encode()
        self.seed = int.from_bytes(hashlib.sha256(raw).digest()[:8], "big")
        self.identity = identity
        self.generator = torch.Generator(device="cpu").manual_seed(self.seed)
        self.draws = 0

    def uniform(self):
        value = float(torch.rand((), generator=self.generator, dtype=torch.float32))
        self.draws += 1
        return value

    def snapshot(self):
        return dict(engine="torch.cpu.float32.uniform.inverseCDF.v2", torch=torch.__version__, seed=self.seed,
            identity=self.identity, draws=self.draws,
            state_b64=base64.b64encode(self.generator.get_state().numpy().tobytes()).decode())

    def restore(self, snapshot):
        if snapshot["identity"] != self.identity or snapshot["torch"] != torch.__version__:
            raise ValueError("RNG version/identity mismatch")
        state = torch.tensor(list(base64.b64decode(snapshot["state_b64"])), dtype=torch.uint8)
        self.generator.set_state(state); self.draws = snapshot["draws"]


def greedy(scores):
    if not scores or any(math.isnan(v) or v == math.inf for v in scores.values()):
        raise ValueError("empty/nonfinite logits")
    maximum = max(scores.values())
    if maximum == -math.inf: raise ValueError("empty finite support")
    return min(i for i,v in scores.items() if v == maximum)


def sample(scores, stream, *, temperature, top_p, top_logprobs):
    if temperature < 0 or not math.isfinite(temperature) or not 0 < top_p <= 1:
        raise ValueError("invalid sampler")
    greedy(scores)  # validate all values, including greedy-ablation inputs
    ids = sorted(scores)
    logits = torch.tensor([scores[i] for i in ids], dtype=torch.float32)
    logits = logits / (temperature if temperature > 0 else 1.)
    if top_p < 1:
        order = sorted(range(len(ids)), key=lambda j: (-float(logits[j]), ids[j]))
        probabilities = torch.softmax(logits[order], 0)
        cumulative = torch.cumsum(probabilities, 0)
        for k,j in enumerate(order):
            if k and float(cumulative[k-1]) >= top_p: logits[j] = -math.inf
    logprobs = torch.log_softmax(logits, 0)
    probabilities = torch.softmax(logits, 0)
    draw = None
    if temperature == 0:
        selected = greedy(scores)
    else:
        u = stream.uniform(); total = 0.; selected = next(i for i,p in reversed(list(zip(ids,probabilities.tolist()))) if p > 0)
        for i,p in zip(ids, probabilities.tolist()):
            total += p
            if u < total: selected = i; break
        draw = dict(index=stream.draws-1, uniform=u)
    positions = {i:j for j,i in enumerate(ids)}
    # vLLM builds {sampled_token: logprob} then updates it with top-k.
    # Python dict retains sampled-token-first order even when it is not top1.
    row = {selected: float(logprobs[positions[selected]])}
    ranked = sorted(ids, key=lambda i: (-float(logprobs[positions[i]]), i))
    for i in ranked[:top_logprobs]: row[i] = float(logprobs[positions[i]])
    return selected, row, draw


def cgrs_confidence(rows):
    if not rows: return dict(confidence=0., rows=0, used_rows=0)
    entropies = []
    for row in rows[1:]:
        if row:
            ps = [np.exp(v).item() for v in row.values()]
            entropies.append(-sum(p*math.log(p) for p in ps if p > 0))
    if not entropies: return dict(confidence=0., rows=len(rows), used_rows=0)
    if len(rows[0]) <= 1: raise ValueError("undefined author entropy denominator")
    confidence = 1 - float(np.mean(entropies)) / float(np.log(len(rows[0])))
    return dict(confidence=confidence, rows=len(rows), used_rows=len(entropies),
                first_row_width=len(rows[0]), sum_partial_entropy=sum(entropies))


def deer_confidence(rows, aggregation="avg2"):
    ps = [float(torch.exp(torch.tensor(next(iter(row.values())), dtype=torch.float32)))
          for row in rows[1:] if row]
    if not ps: raise ValueError("DEER confidence has no eligible returned rows")
    if any(not math.isfinite(p) or not 0 <= p <= 1 for p in ps): raise ValueError("invalid returned log probability")
    logs = sum(math.log(max(p, 1e-10)) for p in ps)
    values = {"avg1":sum(ps)/len(ps), "avg2":math.exp(logs/len(ps)), "min":min(ps)}
    if aggregation not in values: raise ValueError("unsupported author aggregation")
    return dict(confidence=values[aggregation], aggregation=aggregation, count=len(ps),
                sum_probability=sum(ps), sum_log_probability=logs, minimum_probability=min(ps),
                exp_dtype="float32", slice="returned_rows[1:n] includes last", floor=1e-10)


def make_cgrs_processor(ids, probability, rng, observer):
    """Capture each batch item's p/RNG by value, avoiding upstream late binding."""
    ids, probability = tuple(ids), float(probability)
    def process(scores):
        u = rng.uniform(); masked = u < probability
        observer(dict(probability=probability, uniform=u, draw_index=rng.draws-1, mask=masked))
        return {i:(-math.inf if masked and i in ids else v) for i,v in scores.items()}
    return process

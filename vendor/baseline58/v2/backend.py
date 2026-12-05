"""Injectable prediction/cache/tokenizer contracts and explicitly synthetic mocks."""
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Mapping, Protocol, Sequence


class Codec(Protocol):
    def encode(self, text: str) -> Sequence[int]: ...
    def decode(self, ids: Sequence[int]) -> str: ...


@dataclass(frozen=True)
class Call:
    prefix: tuple[int, ...]
    cache: Any
    stream: str
    input_tokens: int
    prefill: int = 0
    replay: int = 0
    incremental: int = 0
    reuse_prefix_tokens: int = 0

    def __post_init__(self):
        if min(self.input_tokens, self.prefill, self.replay, self.incremental) < 0:
            raise ValueError("negative input costs")
        if self.input_tokens != self.prefill + self.replay + self.incremental:
            raise ValueError("input cost categories must partition actual input")


@dataclass
class Prediction:
    logits: Mapping[int, float]
    cache: Any


class Backend(Protocol):
    """plan is forward-free; predict consumes exactly its declared input cost.

    Returned cache represents the entire prefix, before the next token commit.
    fork must give independent mutable KV storage. Actual model/device/physical
    alias validation remains a separate real-model gate, never a mock claim.
    """
    kind: str
    def plan(self, prefix: Sequence[int], cache: Any, stream: str) -> Call: ...
    def predict(self, call: Call) -> Prediction: ...
    def fork(self, cache: Any) -> Any: ...
    def fingerprint(self, cache: Any) -> Any: ...
    def release(self, cache: Any) -> None: ...


class MockBackend:
    kind = "SYNTHETIC_TEST_NO_LRM"

    def __init__(self, rule, *, fail_at=None):
        self.rule = rule
        self.fail_at = fail_at or {}
        self.calls = {"main": 0, "probe": 0}
        self.plans = []

    def plan(self, prefix, cache, stream):
        prefix = tuple(prefix)
        if not prefix: raise ValueError("empty model prefix")
        old = () if cache is None else cache["tokens"]
        if not old:
            call = Call(prefix, cache, stream, len(prefix), prefill=len(prefix))
        elif len(prefix) > len(old) and prefix[:len(old)] == old:
            n = len(prefix)-len(old)
            call = Call(prefix, cache, stream, n, reuse_prefix_tokens=len(old), **({"incremental": n} if n == 1 else {"prefill": n}))
        elif prefix == old:
            # Explicit last-token replay; never disguise it as a free forward.
            call = Call(prefix, cache, stream, 1, replay=1,reuse_prefix_tokens=len(prefix)-1)
        else:
            common=0
            for a,b in zip(old,prefix):
                if a!=b: break
                common+=1
            reuse=min(common,len(prefix)-1)
            # Crop changed uncommitted suffix; do not re-prefill a 16k context.
            call = Call(prefix, cache, stream, len(prefix)-reuse, replay=len(prefix)-reuse,reuse_prefix_tokens=reuse)
        return call

    def predict(self, call):
        i = self.calls[call.stream]; self.calls[call.stream] += 1
        self.plans.append(call)
        if self.fail_at.get(call.stream) == i:
            raise RuntimeError("SYNTHETIC_BACKEND_FAILURE_"+call.stream)
        logits = self.rule(call.prefix, call.stream, i)
        cache = call.cache if call.cache is not None else {"tokens": (), "mutations": []}
        cache["tokens"] = call.prefix
        cache["mutations"].append((call.stream, i))
        return Prediction(dict(logits), cache)

    def fork(self, cache):
        return deepcopy(cache)

    def fingerprint(self, cache):
        return deepcopy(cache)

    def release(self, cache):
        pass


class MockCodec:
    """Characters plus explicit compound tokens, never a real model tokenizer."""
    def __init__(self, compounds=None):
        self.special = {151643: "<|endoftext|>", 151649: "</think>"}
        self.special.update(compounds or {})

    def encode(self, text):
        result = []
        specials = sorted(self.special.items(), key=lambda x: -len(x[1]))
        while text:
            match = next(((i,s) for i,s in specials if text.startswith(s)), None)
            if match:
                i,s = match; result.append(i); text = text[len(s):]
            else:
                result.append(ord(text[0])); text = text[1:]
        return result

    def decode(self, ids):
        return "".join(self.special[i] if i in self.special else chr(i) for i in ids)


class ExactTokenizerCodec:
    """Wrapper accepts an already verified tokenizer; it cannot load an LRM."""
    def __init__(self, tokenizer): self.tokenizer = tokenizer
    def encode(self, text): return self.tokenizer.encode(text, add_special_tokens=False)
    def decode(self, ids):
        return self.tokenizer.decode(list(ids), skip_special_tokens=False, clean_up_tokenization_spaces=False)

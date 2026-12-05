"""Explicit token-preserving versus author text-reencoding operations."""
from dataclasses import dataclass,asdict
import hashlib
import json

PRESERVE='token_prefix_preserving_v3'
AUTHOR='author_text_reencode_v3'
STRICT='strict_context_reencode_v2'


def ids_sha(ids): return hashlib.sha256(json.dumps(list(ids)).encode()).hexdigest()


def common_prefix(a,b):
    n=0
    for x,y in zip(a,b):
        if x!=y: break
        n+=1
    return n


@dataclass(frozen=True)
class Mutation:
    mode: str
    before: tuple
    after: tuple
    literal_text: str
    literal_ids: tuple
    lcp: int
    visible_exact: bool
    before_text: str
    after_text: str

    def record(self):
        return dict(mode=self.mode,before_ids_sha256=ids_sha(self.before),after_ids_sha256=ids_sha(self.after),
            prefix_preserved=self.lcp==len(self.before),first_changed_index=None if self.lcp==len(self.before) else self.lcp,
            removed_ids=list(self.before[self.lcp:]),new_suffix_ids=list(self.after[self.lcp:]),
            literal_text=self.literal_text,literal_token_ids=list(self.literal_ids),
            before_visible_text=self.before_text,after_visible_text=self.after_text,
            context_token_delta=len(self.after)-len(self.before),visible_text_exact=self.visible_exact,
            KV_reusable_prefix_tokens=self.lcp,KV_invalidated_tokens=len(self.before)-self.lcp)


def append(codec,prefix,text,mode):
    before=tuple(prefix); literal=tuple(codec.encode(text)); original_text=codec.decode(before)
    canonical=tuple(codec.encode(original_text+text))
    if mode==PRESERVE: after=before+literal
    elif mode in (AUTHOR,STRICT): after=canonical
    else: raise ValueError('unknown explicit boundary mode')
    lcp=common_prefix(before,after)
    if mode==STRICT and lcp!=len(before):
        raise ValueError('v2 strict reencoding changes committed prefix')
    visible=codec.decode(after)==original_text+text
    if not visible: raise ValueError('Token append does not preserve the exact requested visible text')
    return Mutation(mode,before,after,text,literal,lcp,visible,original_text,codec.decode(after))

"""Offline validation of the persisted one-token prefill evidence."""
import math
import re
from .profiles import PAPER_MODELS


def verify_receipt(receipt, *, model, host, instance, kind, concurrency, host_revision):
    if model not in PAPER_MODELS or host_revision!=PAPER_MODELS[model]['revision']:
        raise ValueError('Prefill host revision differs from frozen model')
    if type(concurrency)!=int or concurrency<1 or not re.fullmatch('[0-9a-f]{32}',instance):
        raise ValueError('Invalid prefill concurrency or engine instance')
    expected=dict(schema='paper-engine-prefill-v1',engine=kind,model_key=model,revision=host_revision,
                  host_digest=host,engine_instance=instance)
    batched=concurrency>=2
    if any(receipt.get(k)!=v for k,v in expected.items()) or receipt.get('batch_checked') is not batched:
        raise ValueError('Prefill identity, revision or concurrency mismatch')
    checks=receipt.get('checks')
    groups=[['0-0'],['1-1']]+([['2-0','2-1']] if batched else [])
    tags=[t for g in groups for t in g]
    if not isinstance(checks,list) or [x.get('tag') for x in checks]!=tags:
        raise ValueError('Missing or misordered prefill checks')
    def nonnegative(x):return type(x) in (int,float) and math.isfinite(x) and x>=0
    for row in checks:
        prompt=row.get('prompt');raw=row.get('raw');tag=row['tag'];group=next(g for g in groups if tag in g)
        if (not isinstance(prompt,list) or not prompt or any(type(x)!=int or x<0 for x in prompt)
                or row.get('returned_prompt')!=prompt or sorted(row.get('batch',[]))!=group
                or type(raw)!=int or raw<0 or row.get('projected')!=raw or row.get('tokens')!=[raw]
                or not nonnegative(row.get('max_logit_error'))
                or not re.fullmatch('[0-9a-f]{64}',str(row.get('hidden_sha256')))):
            raise ValueError('Invalid prefill projection, prompt or greedy-token evidence')
        if len(group)==2:
            rel=row.get('relative_hidden_l2');other=row.get('other_prompt_l2')
            if (prompt!=checks[int(tag[-1])]['prompt'] or not nonnegative(rel) or rel>.05
                    or not nonnegative(other) or other==0):
                raise ValueError('Invalid batched prefill row evidence')
    if checks[0]['prompt']==checks[1]['prompt'] or checks[0]['hidden_sha256']==checks[1]['hidden_sha256']:
        raise ValueError('Indistinguishable solo prefill rows')

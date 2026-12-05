from .value_dataset import identity

VERSION = 'qwen3_8b_k3_b16384_ratio06_v1'

def select_roots(events, thinking_end, *, question_id, seed):
    """First natural event plus one middle/back event, at most three unique roots.

    thinking_end is sampling-only metadata. It must never enter predictor inputs.
    """
    legal = sorted((e for e in events if 0 <= e['step'] < thinking_end), key=lambda e: e['step'])
    if len({e['step'] for e in legal}) != len(legal): raise ValueError('Duplicate event positions')
    if not legal: return [], ['first', 'middle50', 'back25']
    result = [{'band': 'first', **legal[0]}]; used = {legal[0]['step']}; missing = []
    for band, lower, upper in [('middle50', .25, .75), ('back25', .75, 1.)]:
        pool = [e for e in legal if e['step'] not in used and lower <= e['step'] / thinking_end < upper]
        if not pool:
            missing.append(band); continue
        chosen = min(pool, key=lambda e: identity(seed, question_id, band, e['step']))
        result.append({'band': band, **chosen}); used.add(chosen['step'])
    return result, missing

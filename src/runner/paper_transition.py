"""One thought-to-answer boundary for the paper collectors and online methods.

Lengths refer to sampled main IDs, including stripped stops. The rendering used
for a new prefill is never used to charge, refund or replenish a rollout.
"""
SEPARATOR = "\n</think>\n\n"


def decode(tok, ids):
    return tok.decode(list(ids), skip_special_tokens=False, clean_up_tokenization_spaces=False)


def thinking_limit(cfg):
    return int(cfg["formal_main_budget"] * cfg["think_ratio"])


def stops(cfg, phase):
    ids = list(cfg["source"]["eos_ids"])
    if phase == "thinking":
        ids.append(cfg["source"]["close_think_id"])
    return list(dict.fromkeys(ids))


def boundary(cfg, last, used, *, early_exit=False):
    if not 0 < used <= thinking_limit(cfg):
        raise ValueError("Invalid charged thinking length")
    if last == cfg["source"]["close_think_id"]:
        return "natural"
    if last in cfg["source"]["eos_ids"]:
        return "thinking_eos"
    if used == thinking_limit(cfg):
        return "budget"
    if early_exit:
        return "early_exit"
    raise ValueError("Unexplained interruption during thinking")


def handoff(tok, cfg, prompt, thought, *, history=None, early_exit=False):
    """Keep the original prompt. Authors may suppress/reinsert their own chunk stops."""
    n = len(thought)
    reason = boundary(cfg, thought[-1] if thought else None, n, early_exit=early_exit)
    end = n - int(reason in ("natural", "thinking_eos"))
    if history is None:
        history = decode(tok, thought[:end])
    tail = history.rstrip("\r\n") + SEPARATOR
    ids = list(prompt) + list(tok.encode(tail, add_special_tokens=False))
    remaining = cfg["formal_main_budget"] - n
    if len(ids) + remaining > cfg["context"]:
        raise ValueError("Answer would exceed model context")
    details = dict(transition_reason=reason, thinking_tokens=n,
                   thinking_content_tokens=end, answer_limit=remaining,
                   forced_close=reason == "budget")
    return ids, tail, details


def termination(cfg, answer, limit):
    if not 0 < len(answer) <= limit:
        raise ValueError("Invalid answer length")
    if answer[-1] in cfg["source"]["eos_ids"]:
        return "EOS"
    if len(answer) == limit:
        return "MAX_NEW_TOKENS"
    raise ValueError("Unexplained answer termination")


def solve(session, prompt, prefix=()):
    """Generate a full answer. An E5 replay inherits, but never regenerates, its prefix."""
    cfg, tok = session.cfg, session.tok
    prefix = list(prefix)
    limit = thinking_limit(cfg) - len(prefix)
    if limit <= 0 or any(i in stops(cfg, "thinking") for i in prefix):
        raise ValueError("Expected an open, pre-boundary prefix")
    _, thought, _ = session.generate(list(prompt) + prefix, limit, phase="thinking")
    ids, tail, details = handoff(tok, cfg, prompt, prefix + thought)
    _, answer, _ = session.generate(ids, details["answer_limit"], phase="answer")
    return dict(details, text=tail + decode(tok, answer),
                termination=termination(cfg, answer, details["answer_limit"]),
                G_main=len(thought) + len(answer), answer_tokens=len(answer))


def check_contract(spec):
    """Fail before a run if a declared comparison differs from the executable settings."""
    expected = dict(version='shared-answer-v1', separator=SEPARATOR, thinking_limit=9830,
                    thinking_eos='answer', deer_quota_buffer=0)
    common = dict(engine='vllm', dtype='bfloat16', main_temperature=0, top_p=1,
                  max_model_len=32768, max_main_new_tokens=16384, think_ratio=.6,
                  force_think_close=True, answer_reserve_tokens=6554)
    profiles = spec['profiles']
    if (spec['transition'] != expected or set(profiles) != {'collect_ratio06_b16384','eval_ratio06_b16384'}
            or any(p.get(k) != v for p in profiles.values() for k, v in common.items())
            or profiles['eval_ratio06_b16384']['method_specific_transitions'] is not False
            or profiles['eval_ratio06_b16384']['common_event_close_step_zero_based'] != 9830
            or spec['baselines']['TALE_EP']['estimate_max_new_tokens'] != 1024
            or spec['baselines']['CGRS']['extra_initial_instruction'] is not False):
        raise ValueError('Paper training and evaluation must use the matched optimization protocol')


def check_online(cfg, method, prompt, result, calls):
    """Check semantic phases while the actual prompt and committed IDs are available."""
    main = [c for c in calls if c['role'] == 'main']
    estimates = [c for c in calls if c['role'] == 'estimate']
    n = result.get('prefix_length', 0)
    if not main or (method not in ('TALE-EP','NoThinking') and main[0]['prompt_ids'][:len(prompt)] != prompt):
        raise ValueError('Invalid shared starting prompt')
    if method not in ('TALE-EP','NoThinking','E5Suppress') and main[0]['prompt_ids'] != prompt:
        raise ValueError('Unexpected instruction inserted in the initial prompt')
    if (len(estimates) != int(method == 'TALE-EP') or
            sum(len(c['ids']) for c in estimates) != result.get('G_estimate', 0) or
            sum(len(c['ids']) for c in calls if c['role']=='probe') != result.get('G_probe', 0)):
        raise ValueError('Incorrect auxiliary generation ledger')
    if method == 'NoThinking':
        if len(calls)!=1 or main[0]['phase']!='answer' or main[0]['limit']!=cfg['formal_main_budget']:
            raise ValueError('NoThinking must use one completed-thinking prefill')
        return
    if result['termination'].startswith('METHOD_'):
        # Author-defined confidence failures have no fabricated answer.
        return
    if (len(main)<2 or calls[-1]['phase']!='answer' or main[-1]['phase']!='answer'
            or any(c['phase']!='thinking' for c in main[:-1])):
        raise ValueError('Expected thinking followed by one final answer')
    used = n
    for c in main[:-1]:
        if c['limit'] != thinking_limit(cfg)-used:
            raise ValueError('Thinking quota drift')
        used += len(c['ids'])
    answer = main[-1]
    base = prompt if method == 'E5Suppress' else main[0]['prompt_ids']
    if (used != result['thinking_tokens'] or answer['limit'] != cfg['formal_main_budget']-used
            or result['answer_limit'] != answer['limit'] or result['answer_tokens'] != len(answer['ids'])
            or answer['prompt_ids'][:len(base)] != base
            or method != 'CGRS' and answer['events']
            or result['termination'] != termination(cfg, answer['ids'], answer['limit'])):
        raise ValueError('Answer prefill, budget or terminal evidence differs from the shared protocol')

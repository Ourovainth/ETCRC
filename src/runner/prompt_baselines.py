"""Prompt-based methods on the frozen Qwen3 evaluation panel."""
import re
from .cli import encode


def prefilled_ids(tok, prompt, thought, *, audited_prefix=False):
    text = tok.decode(prompt, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if text.endswith('<think>\n'):
        opening = ''
    elif audited_prefix or text.endswith('<|im_start|>assistant\n'):
        opening = '<think>\n'
    else:
        raise ValueError('Unexpected assistant generation prefix')
    return prompt + tok.encode(opening + thought + '\n</think>\n\n', add_special_tokens=False)


def generate_prompt_baseline(session, tok, cfg, method, question, settings, *, solve=None):
    budget = cfg['formal_main_budget']
    estimate_cost = 0
    details = {}

    def generate(stage, ids, limit):
        _, output, _ = session.generate(ids, limit)
        session.requests[-1].update(stage=stage, prompt_ids=ids)
        return output

    if method == 'NoThinking':
        prompt = prefilled_ids(tok, question['prompt'], settings['thought'], audited_prefix='stage_profile' in cfg)
    else:
        body = settings['estimator_instruction'] + '\n\nBelow is the question:\n\nQuestion: "' + question['question'] + '"\n'
        is_qwen3 = cfg.get('model','Qwen/Qwen3').startswith('Qwen/Qwen3-')
        estimate_prompt = tok.apply_chat_template([dict(role='user', content=body)], tokenize=True,
                                                  add_generation_prompt=True, **({'enable_thinking':False} if is_qwen3 else {}))
        if not is_qwen3:
            estimate_prompt = prefilled_ids(tok,list(estimate_prompt),'',audited_prefix=True)
        output = generate('estimate', estimate_prompt, settings['estimate_max_tokens'])
        estimate_cost = len(output)
        reply = tok.decode(output, skip_special_tokens=False)
        match = re.search(r'\[\[([0-9]+)\]\]', reply)
        predicted = int(match[1]) if match else -1
        details = dict(estimated_budget=predicted, estimate_reply=reply,estimate_ids=output,estimate_last_id=output[-1])
        instruction = settings['budget_instruction'].format(budget=predicted)
        prompt = encode(tok, cfg, question['question'] + '\n\n' + instruction)

        if solve is not None:
            details.update(estimate_parse_success=match is not None,
                           estimate_hit_limit=estimate_cost == settings['estimate_max_tokens'] and
                           output[-1] not in cfg["source"]["eos_ids"])
            return dict(solve(session, prompt), **details, G_estimate=estimate_cost)

    output = generate('answer', prompt, budget)
    eos = output[-1] in cfg['source']['eos_ids']
    if not eos and len(output) != budget:
        raise ValueError('Incomplete answer request')
    return dict(**details, text=tok.decode(output, skip_special_tokens=False, clean_up_tokenization_spaces=False),
                termination='EOS' if eos else 'MAX_NEW_TOKENS', G_main=len(output), G_estimate=estimate_cost)

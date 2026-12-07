"""Prompt-based methods on the frozen Qwen3 evaluation panel."""
import re
from .cli import encode


def prefilled_ids(tok, prompt, thought):
    text = tok.decode(prompt, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if text.endswith('<think>\n'):
        opening = ''
    elif text.endswith('<|im_start|>assistant\n'):
        opening = '<think>\n'
    else:
        raise ValueError('Unexpected assistant generation prefix')
    return prompt + tok.encode(opening + thought + '\n</think>\n\n', add_special_tokens=False)


def generate_prompt_baseline(session, tok, cfg, method, question, settings):
    budget = cfg['formal_main_budget']
    estimate_cost = 0
    details = {}

    def generate(stage, ids, limit):
        _, output, _ = session.generate(ids, limit)
        session.requests[-1].update(stage=stage, prompt_ids=ids)
        return output

    if method == 'NoThinking':
        prompt = prefilled_ids(tok, question['prompt'], settings['thought'])
    else:
        body = settings['estimator_instruction'] + '\n\nBelow is the question:\n\nQuestion: "' + question['question'] + '"\n'
        estimate_prompt = tok.apply_chat_template([dict(role='user', content=body)], tokenize=True,
                                                  add_generation_prompt=True, enable_thinking=False)
        replay = question.get('replay_estimate')
        if replay is None:
            output = generate('estimate', estimate_prompt, settings['estimate_max_tokens'])
        else:
            if replay['prompt_ids'] != estimate_prompt or replay['limit'] != settings['estimate_max_tokens']:
                raise ValueError('Original estimate prompt or generation limit differs')
            output = replay['ids']
            session.requests.append(dict(replay, reused=True))
        estimate_cost = len(output)
        reply = tok.decode(output, skip_special_tokens=False)
        match = re.search(r'\[\[(\d+)\]\]', reply)
        predicted = int(match[1]) if match else -1
        details = dict(estimated_budget=predicted, estimate_reply=reply)
        instruction = settings['budget_instruction'].format(budget=predicted)
        prompt = encode(tok, cfg, question['question'] + '\n\n' + instruction)

    output = generate('answer', prompt, budget)
    eos = output[-1] in cfg['source']['eos_ids']
    if not eos and len(output) != budget:
        raise ValueError('Incomplete answer request')
    return dict(**details, text=tok.decode(output, skip_special_tokens=False, clean_up_tokenization_spaces=False),
                termination='EOS' if eos else 'MAX_NEW_TOKENS', G_main=len(output), G_estimate=estimate_cost)

import math

from .value_dataset import atomic_json,file_sha,identity,prefix_archive,validate_features

ACTION='suppress_pre_argmax_v1'

def argmax_action(raw,triggers,action='Allow'):
    """Torch max uses the first/lowest index on ties, including after masking."""
    import torch
    if raw.ndim!=1 or raw.numel()<1 or action not in ('Allow','Suppress'):raise ValueError('Invalid greedy input')
    value,index=torch.max(raw,dim=0);value=float(value.item());candidate=int(index.item())
    if not math.isfinite(value):raise ValueError('Nonfinite greedy maximum (NaN/+inf/all -inf)')
    if any(type(i) is not int or not 0<=i<raw.numel() for i in triggers):raise ValueError('Trigger ID outside logits')
    committed=candidate;fallback=None;effective='Allow'
    if action=='Suppress' and candidate in triggers:
        masked=raw.clone();masked[list(triggers)]=-math.inf
        other,chosen=torch.max(masked,dim=0)
        if not bool(torch.isfinite(other)):fallback='EMPTY_NON_TRIGGER_LOGITS'
        else:committed=int(chosen.item());effective='Suppress'
    return {'candidate_token_id':candidate,'committed_token_id':committed,'candidate_is_trigger':candidate in triggers,
        'candidate_raw_logit':value,'committed_raw_logit':float(raw[committed].item()),
        'requested_action':action,'effective_action':effective,'fallback_reason':fallback}

def raw_features(raw,triggers,decision):
    import torch
    z=raw.detach().double();candidate=decision['candidate_token_id']
    if bool(torch.isnan(z).any()) or bool(torch.isposinf(z).any()):raise ValueError('Invalid checkpoint logits')
    probabilities=torch.softmax(z,dim=0);top=torch.topk(z,min(2,z.numel())).values
    alternative=argmax_action(raw,triggers,'Suppress');token=alternative['committed_token_id']
    ids=torch.arange(z.numel(),device=z.device)
    rank=1+int(((z>z[token])|((z==z[token])&(ids<token))).sum().item())
    positive=probabilities[probabilities>0]
    return {'raw_softmax_candidate_probability':float(probabilities[candidate].item()),
        'raw_softmax_entropy':float((-positive*positive.log()).sum().item()),
        'raw_softmax_trigger_mass':float(probabilities[list(triggers)].sum().item()),
        'raw_softmax_top1_top2_margin':float(probabilities[candidate].item())-(float(torch.topk(probabilities,2).values[1].item()) if z.numel()>1 else 0.),
        'suppression_alternative_id':token,'suppression_original_rank':rank,
        'suppression_logit_gap':float((z[candidate]-z[token]).item()),
        'suppression_raw_probability':float(probabilities[token].item()),
        'raw_logit_margin':float((top[0]-top[1]).item()) if len(top)>1 and bool(torch.isfinite(top[1])) else 0.,
        'raw_logit_margin_defined':bool(len(top)>1 and torch.isfinite(top[1]))}

def precommit_features(step,budget,candidate,history,closed,diagnostics):
    positions,tokens=history
    f={'candidate_token_id':candidate,'candidate_probability_q':1.,'trigger_probability_mass_q':1.,
       'q_entropy_nats':0.,'q_support_size':1,'top1_probability':1.,'top2_probability':0.,'probability_margin':1.,
       'candidate_rank_q':1,'candidate_raw_logit':diagnostics['candidate_raw_logit'],
       'raw_logit_margin':diagnostics['raw_logit_margin'],'generated_tokens_before_candidate':step,
       'remaining_token_budget':budget-step,'budget_used_fraction':step/budget,
       'previous_trigger_count':len(positions),'tokens_since_previous_trigger':step-positions[-1] if positions else -1,
       'previous_trigger_token_id':tokens[-1] if tokens else -1,
       'previous_same_trigger_count':sum(t==candidate for t in tokens),
       'previous_triggers_in_128_tokens':sum(step-p<=128 for p in positions),'thinking_already_closed':closed}
    validate_features(f);return f

def family(tokenizer,token):return tokenizer.decode([token],clean_up_tokenization_spaces=False).strip().lower()

COMPACT_LOGITS = 'FULL_VOCAB_STATS_V1'


def compact_logit_stats(raw, triggers, decision):
    """Compute exact per-event statistics on the logits device with one scalar vector transfer."""
    import torch
    z = raw.detach().double()
    cand = decision['candidate_token_id']
    if z.ndim != 1 or not z.numel() or cand not in triggers:
        raise ValueError('Compact capture requires a legal trigger event')
    valid = ~(z.isnan().any() | z.isposinf().any())
    idx = torch.arange(z.numel(), device=z.device)
    p = z.softmax(dim=0)
    trig = sorted(triggers)
    masked=z.clone()
    masked[trig]=-torch.inf
    value, alt=masked.max(dim=0)
    supported=value.isfinite()
    token=torch.where(supported,alt,cand)
    alt_value=z[token]
    second=z.topk(min(2,z.numel())).values[-1]
    margin_defined=second.isfinite() & (z.numel()>1)
    p2=p.topk(2).values[-1] if z.numel()>1 else p.new_zeros(())
    values=torch.stack([valid,z.argmax(),z[cand],token,alt_value,supported,z.isfinite().sum(),
        (z==z[cand]).sum(),torch.where(supported,(masked==value).sum(),0),
        1+((z>alt_value)|((z==alt_value)&(idx<token))).sum(),
        p[cand],-torch.special.xlogy(p,p).sum(),p[trig].sum(),p[cand]-p2,p[token],
        z[cand]-alt_value,torch.where(margin_defined,z[cand]-second,0.),margin_defined]).tolist()
    ok,original,score,alt,alt_score,support,finite,ties,alt_ties,rank,pc,entropy,mass,pm,pa,gap,lm,defined=values
    if not ok or not math.isfinite(score) or int(original)!=cand or (decision.get('candidate_raw_logit') is not None and score!=decision['candidate_raw_logit']):
        raise ValueError('Candidate or precommit logit mismatch')
    return dict(candidate_token_id=cand,candidate_raw_logit=score,suppression_alternative_id=int(alt),
        suppression_committed_raw_logit=alt_score,suppression_has_support=bool(support),vocabulary_size=z.numel(),
        finite_support_size=int(finite),candidate_tie_count=int(ties),nontrigger_max_tie_count=int(alt_ties),
        tie_break='lowest_token_id',suppression_original_rank=int(rank),raw_softmax_candidate_probability=pc,
        raw_softmax_entropy=entropy,raw_softmax_trigger_mass=mass,raw_softmax_top1_top2_margin=pm,
        suppression_raw_probability=pa,suppression_logit_gap=gap,raw_logit_margin=lm,raw_logit_margin_defined=bool(defined))


def compact_action(obs, triggers):
    """Recover the original requested S action without recalculating logits on a new batch shape."""
    d=obs['logit_features']
    cand=d['candidate_token_id']; alt=d['suppression_alternative_id']; supported=d['suppression_has_support']
    z=d['candidate_raw_logit']; alt_z=d['suppression_committed_raw_logit']
    if (obs.get('logit_storage')!=COMPACT_LOGITS or cand!=obs['features']['candidate_token_id'] or
            cand not in triggers or not (0<=alt<d['vocabulary_size']) or
            not 1<=d['candidate_tie_count']<=d['finite_support_size']<=d['vocabulary_size'] or
            d['tie_break']!='lowest_token_id' or not math.isfinite(z) or not math.isfinite(alt_z) or
            z-alt_z!=d['suppression_logit_gap'] or z<alt_z or
            not 1<=d['suppression_original_rank']<=d['finite_support_size'] or
            (supported and (alt in triggers or d['nontrigger_max_tie_count']<1)) or
            (not supported and (alt!=cand or d['nontrigger_max_tie_count']!=0 or alt_z!=z))):
        raise ValueError('Invalid compact suppression evidence')
    return dict(candidate_token_id=cand,committed_token_id=alt,candidate_is_trigger=True,
                candidate_raw_logit=z,committed_raw_logit=alt_z,requested_action='Suppress',
                effective_action='Suppress' if supported else 'Allow',
                fallback_reason=None if supported else 'EMPTY_NON_TRIGGER_LOGITS')

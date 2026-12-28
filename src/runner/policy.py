from collections import defaultdict
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

def path_probabilities(logits, indices, actions, mask):
    """Enumerate controller randomness exactly; padding contributes log(1)."""
    selected = logits[indices]
    log_probability = torch.where(actions, F.logsigmoid(selected), F.logsigmoid(-selected))
    return torch.exp(torch.where(mask, log_probability, 0.).sum(dim=1))

def fit_preprocessing(hidden, groups):
    """Fit per-coordinate moments on the unique training states."""
    if hidden.ndim != 2 or not len(hidden) or not np.isfinite(hidden).all():
        raise ValueError('Invalid training hidden states')
    mean = hidden.mean(axis=0, dtype=np.float64)
    scale = hidden.std(axis=0, dtype=np.float64)
    scale[scale < 1e-9] = 1.
    prep = dict(mean=mean, scale=scale, training_groups=np.array(sorted(set(groups))))
    return ((hidden - mean) / scale).astype(np.float32), prep

def select_checkpoints(models, rows, epsilon=.01):
    """Select one epoch on the fixed validation panel."""
    grouped = defaultdict(list)
    for m in models: grouped[m['feature_family'], m['method'], m['epoch']].append(m)
    bymodel = defaultdict(list)
    for r in rows: bymodel[r['policy']].append(r)
    reference_groups = None
    for m in models:
        gids = {r['group_id'] for r in bymodel[m['name']]}
        if len(gids) != 100: raise ValueError('Validation requires100 distinct question groups per model')
        if reference_groups is None: reference_groups = gids
        elif gids != reference_groups: raise ValueError('Checkpoint validation populations differ')
    choices = defaultdict(list)
    for (family, method, epoch), ms in grouped.items():
        expected_seeds = {2026110401}
        if {m['seed'] for m in ms} != expected_seeds: raise ValueError('Incomplete prespecified seed family')
        local = [r for m in ms for r in bymodel[m['name']]]
        if len(local) != 100 * len(ms) or any(len(bymodel[m['name']]) != 100 for m in ms):
            raise ValueError('Checkpoint selection requires all100 unlimited validation questions for every fixed seed')
        loss = -float(np.mean([r['accuracy_change_vs_Vanilla'] for r in local]))
        saving = float(np.mean([r['tokens_saved_vs_Vanilla'] for r in local]))
        J = float(np.mean([r['accuracy'] - r['total_tokens'] / 20480 for r in local]))
        per_seed = [{'seed': m['seed'],
            'correctness_loss': -float(np.mean([r['accuracy_change_vs_Vanilla'] for r in bymodel[m['name']]])),
            'tokens_saved': float(np.mean([r['tokens_saved_vs_Vanilla'] for r in bymodel[m['name']]]))} for m in ms]
        choices[family, method].append({'feature_family': family, 'method': method, 'epoch': epoch,
            'mean_validation_J': J, 'correctness_loss': loss, 'tokens_saved': saving,
            'empirical_feasible': all(r['correctness_loss'] <= epsilon + 1e-12 and r['tokens_saved'] > 0 for r in per_seed),
            'per_seed': per_seed, 'models': ms})
    selected = []; diagnostics = []
    for group, candidates in sorted(choices.items()):
        eligible = [c for c in candidates if c['empirical_feasible']]
        chosen = max(eligible or candidates, key=lambda c: (c['mean_validation_J'], -c['epoch']))
        diagnostics.append({**{k:v for k,v in chosen.items() if k != 'models'},
            'deployment_fallback': None if eligible else 'AlwaysAllow', 'formal_risk_guarantee': False,
            'all_candidates': [{k:v for k,v in c.items() if k != 'models'} for c in candidates]})
        selected.extend({**m, 'empirically_deployable': bool(eligible)} for m in chosen['models'])
    return selected, diagnostics

CHEAP_KEYS = (
    'generated_tokens_before_candidate', 'budget_used_fraction', 'remaining_token_budget',
    'previous_trigger_count', 'previous_triggers_in_128_tokens', 'tokens_since_previous_trigger',
    'previous_same_trigger_count', 'raw_softmax_candidate_probability', 'raw_softmax_entropy',
    'raw_softmax_top1_top2_margin', 'raw_softmax_trigger_mass', 'suppression_raw_probability',
    'suppression_logit_gap', 'suppression_original_rank', 'raw_logit_margin',
)
FAMILIES = ('wait', 'but', 'alternatively', 'hmm')


def cheap_from_observation(obs, family):
    fields = {**obs['features'], **obs['logit_features']}
    return np.asarray([fields[k] for k in CHEAP_KEYS] +
                      [int(f == FAMILIES.index(family)) for f in range(4)], dtype=np.float32)


def cheap_tensor(logits, candidate_ids, trigger_ids, family_ids, steps, histories, budget=16384):
    """Causal pre-commit features. Empty non-trigger support uses the original candidate."""
    z = logits.double()
    if z.ndim != 2 or not z.shape[1]:
        raise ValueError('Expected [events,vocabulary] logits')
    device = z.device
    candidates = candidate_ids.tolist() if isinstance(candidate_ids, torch.Tensor) else list(candidate_ids)
    candidate_ids = torch.as_tensor(candidates, device=device, dtype=torch.long)
    steps = [int(v) for v in steps]
    history_cols = []
    for step, candidate, hist in zip(steps, candidates, histories, strict=True):
        history_cols.append([step, step / budget, budget-step, len(hist),
                             sum(step-p <= 128 for p, _ in hist), step-hist[-1][0] if hist else -1,
                             sum(t == candidate for _, t in hist)])
    p = z.softmax(1)
    rows = torch.arange(len(z), device=device)
    triggers = list(trigger_ids)
    masked = z.clone()
    masked[:,triggers] = -torch.inf
    best, alt = masked.max(1)
    alt = torch.where(best.isfinite(), alt, candidate_ids)
    alt_z = z[rows, alt]
    ids = torch.arange(z.shape[1], device=device)
    rank = 1 + ((z > alt_z[:,None]) | ((z == alt_z[:,None]) & (ids < alt[:,None]))).sum(1)
    pc = p[rows,candidate_ids]
    second = z.topk(min(2,z.shape[1]),dim=1).values[:,-1]
    margin = z[rows,candidate_ids] - second
    second_p = p.topk(2,dim=1).values[:,1] if z.shape[1]>1 else torch.zeros_like(pc)
    stats = torch.stack((pc, -torch.special.xlogy(p,p).sum(1), pc-second_p,
                         p[:,triggers].sum(1), p[rows,alt], z[rows,candidate_ids]-alt_z,
                         rank, torch.where(margin.isfinite(), margin, 0.)),dim=1)
    family = F.one_hot(torch.as_tensor(family_ids,dtype=torch.long, device=device),4)
    return torch.cat((torch.as_tensor(history_cols,device=device,dtype=torch.float64),stats,family),dim=1).float()


class Actor(nn.Module):
    """Frozen controller and preprocessing. Historical checkpoints retain their linear head."""
    def __init__(self, checkpoint):
        super().__init__()
        from pathlib import Path
        from treecore.value_dataset import file_sha
        from . import etcrc
        path = Path(checkpoint)
        state = torch.load(path,map_location='cpu',weights_only=True)
        self.dynamic = state.get('method') == etcrc.METHOD
        paper = self.dynamic or state.get('method') == 'PaperLinearTree-v0.2'
        if not paper and state.get('method') != 'FullHiddenLinearTree':
            raise ValueError('Unsupported checkpoint method')
        self.family = state['family'] if paper else 'FullHidden'
        prepfile = path.parent/state.get('prep_file','prep.npz')
        if state.get('prep_sha256') and file_sha(prepfile) != state['prep_sha256']:
            raise ValueError('Preprocessor checksum differs from checkpoint')
        if self.family not in ('FullHidden','Cheap','PCA32','PCA32+Cheap'):
            raise ValueError('Unknown frozen feature family')
        if self.dynamic:
            # The vLLM worker may have a reduced-precision default dtype. Keep the
            # small controller, including the learned threshold, in float32.
            self.network = etcrc.network(state['dimension']).float()
            for key, size in (('center',7), ('spread',7), ('coef',8)):
                v = state.get(key)
                if (not torch.is_tensor(v) or not v.is_floating_point() or v.shape != (size,) or
                        not v.float().isfinite().all() or (key == 'spread' and (v.float() <= 0).any())):
                    raise ValueError(f'Invalid threshold {key}')
                self.register_buffer(key, v.float())
        else:
            self.network = nn.Linear(state['dimension'],1)
        self.network.load_state_dict(state['weights'], strict=True)
        with np.load(prepfile,allow_pickle=False) as prep:
            for key in ('mean','scale','basis','pca_scale','cheap_mean','cheap_scale'):
                if key in prep:
                    arr = prep[key]
                    if not np.isfinite(arr).all() or ('scale' in key and (arr<=0).any()):
                        raise ValueError('Invalid preprocessor')
                    self.register_buffer(key,torch.from_numpy(arr.copy()))
        width = 0
        if self.family == 'FullHidden':
            if self.mean.ndim!=1 or self.scale.shape!=self.mean.shape:
                raise ValueError('Invalid full hidden normalization shape')
            width=self.mean.numel()
        if self.family.startswith('PCA32'):
            if self.mean.ndim!=1 or self.basis.shape!=(32,self.mean.numel()) or self.pca_scale.shape!=(32,):
                raise ValueError('Invalid PCA dimensions')
            width=32
        if 'Cheap' in self.family:
            if self.cheap_mean.shape!=(19,) or self.cheap_scale.shape!=(19,):
                raise ValueError('Invalid Cheap normalization shape')
            width+=19
        if width!=state['dimension'] or any(not torch.isfinite(p).all() for p in self.network.parameters()):
            raise ValueError('Invalid frozen controller head')
        self.eval().requires_grad_(False)

    @torch.inference_mode()
    def decision_tensor(self, hidden, cheap=None, context=None):
        """Return p(S), raw logit, threshold logit and threshold probability, per event."""
        parts=[]
        if self.family != 'Cheap' and (hidden is None or hidden.shape[-1] != self.mean.numel()):
            raise ValueError('Unexpected precommit hidden width')
        if self.family=='FullHidden':
            parts.append((hidden.double()-self.mean)/self.scale)
        if self.family.startswith('PCA32'):
            parts.append(((hidden.double()-self.mean) @ self.basis.T)/self.pca_scale)
        if 'Cheap' in self.family:
            if cheap is None or cheap.shape[-1]!=19:
                raise ValueError('Expected 19 causal Cheap fields')
            parts.append((cheap.double()-self.cheap_mean)/self.cheap_scale)
        x=torch.cat(parts,dim=-1).float()
        if self.dynamic and not torch.isfinite(x).all():
            raise ValueError('Nonfinite controller input')
        score=self.network(x).squeeze(-1)
        if self.dynamic:
            from .etcrc import shift
            if context is None or context.shape != (*score.shape, 7) or not context.isfinite().all():
                raise ValueError('Expected seven finite precommit context features per event')
            threshold=shift(context.float(),self.center,self.spread,self.coef)
        else:
            threshold=torch.zeros_like(score)
        out=torch.stack(((score-threshold).sigmoid(),score,threshold,threshold.sigmoid()),dim=-1)
        if not torch.isfinite(out).all():
            raise ValueError('Nonfinite controller score')
        return out

    def predict_tensor(self, hidden, cheap=None, context=None):
        return self.decision_tensor(hidden,cheap,context)[...,0]

    def predict(self, hidden, cheap=None, context=None):
        device=next(self.network.parameters()).device
        h=None if hidden is None else torch.as_tensor(hidden,device=device)
        if h is not None and h.ndim != 1:
            raise ValueError('Expected one precommit hidden state')
        c=None if cheap is None else torch.as_tensor(cheap,device=device)
        ctx=None if context is None else torch.as_tensor(context,device=device,dtype=torch.float32)
        value=float(self.predict_tensor(h,c,ctx).item())
        if not np.isfinite(value):
            raise ValueError('Nonfinite probability')
        return value

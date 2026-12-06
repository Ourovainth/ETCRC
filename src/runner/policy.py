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

class Actor:
    def __init__(self, checkpoint):
        from pathlib import Path
        path = Path(checkpoint)
        state = torch.load(path, map_location='cpu', weights_only=True)
        if state.get('method') != 'FullHiddenLinearTree':
            raise ValueError('Expected a full-hidden linear tree checkpoint')
        self.network = nn.Linear(state['dimension'], 1)
        self.network.load_state_dict(state['weights'])
        self.network.eval()
        with np.load(path.parent / 'prep.npz', allow_pickle=False) as prep:
            self.mean, self.scale = prep['mean'], prep['scale']
        if self.mean.shape != (state['dimension'],) or self.scale.shape != self.mean.shape:
            raise ValueError('Preprocessing dimensions differ from the checkpoint')
        if not np.isfinite(self.mean).all() or not np.isfinite(self.scale).all() or (self.scale <= 0).any():
            raise ValueError('Invalid hidden normalization')

    def predict(self, hidden):
        if hidden.shape != self.mean.shape:
            raise ValueError('Unexpected pre-commit hidden width')
        features = ((hidden - self.mean) / self.scale).astype(np.float32)
        if not np.isfinite(features).all():
            raise ValueError('Nonfinite predictor input')
        with torch.inference_mode():
            return float(self.network(torch.from_numpy(features)).sigmoid().item())

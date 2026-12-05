from collections import defaultdict
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

NUMERIC = ('generated_tokens_before_candidate','budget_used_fraction','remaining_token_budget',
    'previous_trigger_count','previous_triggers_in_128_tokens','tokens_since_previous_trigger',
    'previous_same_trigger_count','raw_softmax_candidate_probability','raw_softmax_entropy',
    'raw_softmax_top1_top2_margin','raw_softmax_trigger_mass','suppression_raw_probability',
    'suppression_logit_gap','suppression_original_rank','raw_logit_margin')

class PolicyNetwork(nn.Module):
    def __init__(self, dimension, widths=(32, 16)):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(dimension, widths[0]), nn.ReLU(),
            nn.Linear(widths[0], widths[1]), nn.ReLU(),
            nn.Linear(widths[1], 1),
        )

    def forward(self, features):
        return self.layers(features).squeeze(-1)

def path_probabilities(logits, indices, actions, mask):
    """Enumerate controller randomness exactly; padding contributes log(1)."""
    selected = logits[indices]
    log_probability = torch.where(actions, F.logsigmoid(selected), F.logsigmoid(-selected))
    return torch.exp(torch.where(mask, log_probability, 0.).sum(dim=1))

def fit_preprocessing(hidden, cheap, train, groups, seed=2026111309):
    """Bounded rank32 PCA fitted only on training physical states."""
    from sklearn.decomposition import PCA
    if len(train) < 33 or hidden.shape[1] < 32: raise ValueError('Insufficient rank32 training observations')
    pca = PCA(n_components=32, svd_solver='randomized', iterated_power=4, random_state=seed).fit(hidden[train])
    mean = pca.mean_; components = pca.components_.T
    projected = (hidden - mean) @ components
    cm = cheap[train].mean(0); cs = cheap[train].std(0); cs[cs < 1e-9] = 1.
    pm = projected[train].mean(0); ps = projected[train].std(0); ps[ps < 1e-9] = 1.
    fit = {'mean': mean, 'components': components, 'cheap_mean': cm, 'cheap_scale': cs,
        'PCA_mean': pm, 'PCA_scale': ps, 'training_groups': np.array(sorted(set(groups))),
        'solver': np.array('randomized_train_only_seed2026111309')}
    block = np.concatenate([(projected - pm) / ps, (cheap - cm) / cs], axis=1).astype('float32')
    return block, fit

def select_checkpoints(models, rows, epsilon=.01):
    """One epoch per method/family; H+Cheap uses all3 seeds, never the luckiest."""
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
        expected_seeds = {2026110401, 2026110402, 2026110403} if family == 'hidden_cheap' else {2026110401}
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

def causal_inputs(hidden,features,diag,family,prep,feature_family):
    merged={**features,**diag}
    cheap=np.array([merged[k] for k in NUMERIC]+[float(family==x) for x in ['wait','but','alternatively','hmm']],float)
    cheap=(cheap-prep['cheap_mean'])/prep['cheap_scale']
    if feature_family=='hidden_cheap':
        h=(np.asarray(hidden,dtype=float)-prep['mean'])@prep['components']
        h=(h-prep['PCA_mean'])/prep['PCA_scale'];x=np.concatenate([h,cheap,[0.]])
    elif feature_family=='cheap':x=np.concatenate([cheap,[0.]])
    else:raise ValueError('Unexpected feature family')
    x=x.astype('float32')
    if not np.isfinite(x).all():raise ValueError('Nonfinite causal predictor input')
    return x

class Actor:
    def __init__(self, checkpoint):
        from pathlib import Path
        p=Path(checkpoint)
        state=torch.load(p,map_location='cpu',weights_only=True)
        self.network=PolicyNetwork(52,state['widths'])
        self.network.load_state_dict(state['weights'])
        self.network.eval()
        with np.load(p.parent/'prep.npz',allow_pickle=False) as z:self.prep=dict(z)

    def predict(self,hidden,features,diag,family):
        x=causal_inputs(hidden,features,diag,family,self.prep,'hidden_cheap')
        with torch.inference_mode():
            return float(self.network(torch.from_numpy(x)).sigmoid().item())

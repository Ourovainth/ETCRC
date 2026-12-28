"""Dynamic ETCRC. Fit a hidden-state MLP and a bounded precommit threshold on CPU."""
from numbers import Integral

import numpy as np
import torch
from torch import nn

from treecore.tree_pilot import PAPER_DEN


METHOD = "PaperDynamicETCRC-v1"
LAMBDA_TRAIN = 1 / PAPER_DEN
HIDDEN = 16
THINK_LIMIT = 9830
FOLDS = 5
THRESHOLD_EPOCHS = 160
EPOCHS = (40, 160, 600)
_HEAD_LR, _GATE_LR = .003, .02
_DECAY, _CLIP, _PENALTY = .03, 5., 1.e-4
_FAMILIES = ("wait", "but", "alternatively", "hmm")


def recipe():
    """Identity of the training procedure, independent of backbone width and tree depth."""
    return dict(method=METHOD, lambda_train=LAMBDA_TRAIN, mlp_width=HIDDEN, activation="tanh",
                candidate_epochs=list(EPOCHS), selection="max_validation_utility_then_earliest",
                folds=FOLDS, split="permutation(question_count) % folds, grouped by question",
                optimizer="AdamW", head_lr=_HEAD_LR, threshold_lr=_GATE_LR,
                weight_decay=_DECAY, grad_clip=_CLIP, threshold_epochs=THRESHOLD_EPOCHS,
                threshold_penalty=_PENALTY, think_limit=THINK_LIMIT,
                features=["step / think_limit", "log1p(suppression_logit_gap)",
                          "log1p(previous_triggers_in_128_tokens)", *_FAMILIES],
                threshold_normalization="population std, floor 1e-6, clip z to [-4,4]",
                threshold_logit="2*tanh((z@w+b)/2)", decision="sigmoid(score-threshold_logit)>0.5")


def check_training(training, seed):
    """Reject a declared paper recipe that differs from the actual optimization."""
    expected = dict(controller_method=METHOD, seed=seed, candidates=list(EPOCHS),
                    activation="tanh", mlp_width=HIDDEN, learning_rate=_HEAD_LR,
                    weight_decay=_DECAY, clip_norm=_CLIP, threshold_folds=FOLDS,
                    threshold_epochs=THRESHOLD_EPOCHS, threshold_learning_rate=_GATE_LR,
                    threshold_penalty=_PENALTY, threshold_strict_gt=.5,
                    utility_length_denominator=PAPER_DEN)
    for key, value in expected.items():
        if training.get(key) != value:
            raise ValueError(f"ETCRC training protocol mismatch for {key}")


def network(width):
    """Use the fitted input width and stay in float32 even under a BF16 model default."""
    return nn.Sequential(nn.Linear(width, HIDDEN, dtype=torch.float32, device="cpu"), nn.Tanh(),
                         nn.Linear(HIDDEN, 1, dtype=torch.float32, device="cpu"))


def features(step, gap, recent, family):
    """Build causal context before committing the current candidate, on the input device."""
    if step.ndim != 1 or gap.shape != step.shape or recent.shape != step.shape or family.shape != (len(step), 4):
        raise ValueError("Expected three aligned vectors and four trigger-family indicators")
    numeric = torch.stack((step.float() / THINK_LIMIT, gap.float().clamp_min(0).log1p(),
                           recent.float().log1p()), dim=1)
    return torch.cat((numeric, family.float()), dim=1)


def shift(x, center, spread, coef):
    z = ((x - center) / spread).clamp(-4, 4)
    return 2 * torch.tanh((z @ coef[:-1] + coef[-1]) / 2)


def _validate(x, context, plan, returns, node_questions, leaf_questions, question_count):
    if not isinstance(question_count, Integral) or question_count < 1:
        raise ValueError("Invalid panel size")
    if len(plan) != 3:
        raise ValueError("Expected paths, actions and masks")
    paths, actions, mask = plan
    for value, dtype in zip((x, context, returns, paths, actions, mask),
                            (torch.float32, torch.float32, torch.float64, torch.long, torch.bool, torch.bool)):
        if not isinstance(value, torch.Tensor) or value.device.type != "cpu" or value.dtype != dtype:
            raise ValueError(f"Expected CPU tensor of dtype {dtype}")
        if value.is_floating_point() and not value.isfinite().all():
            raise ValueError("Nonfinite training input")
    if (x.ndim != 2 or not x.numel() or context.shape != (len(x), 7)
            or paths.ndim != 2 or not paths.numel() or actions.shape != paths.shape
            or mask.shape != paths.shape or returns.shape != (len(paths),)):
        raise ValueError("Misaligned or empty training data")
    family = context[:, 3:]
    if (not ((family == 0) | (family == 1)).all() or not (family.sum(1) == 1).all()
            or (context[:, :3] < 0).any() or (context[:, 0] >= 1).any()):
        raise ValueError("Invalid precommit context")
    if not mask[:, 0].all() or (mask[:, 1:] & ~mask[:, :-1]).any():
        raise ValueError("Paths must start at a root and have only trailing padding")
    nodes, leaves = np.asarray(node_questions), np.asarray(leaf_questions)
    for ids, length in ((nodes, len(x)), (leaves, len(paths))):
        if (ids.shape != (length,) or ids.dtype.kind not in "iu" or ids.min() < 0
                or ids.max() >= question_count):
            raise ValueError("Invalid question indices")
    active = paths[mask].numpy()
    if active.min() < 0 or active.max() >= len(x) or len(np.unique(active)) != len(x):
        raise ValueError("Missing or out-of-range training nodes")
    if not np.array_equal(nodes[active], np.repeat(leaves, mask.sum(1).numpy())):
        raise ValueError("A path crosses question boundaries")
    return (paths.masked_fill(~mask, 0), actions, mask), nodes, leaves


def _fit_mlp(x, plan, reward, epochs, seed, heldout=None):
    from .policy import path_probabilities

    torch.random.default_generator.manual_seed(seed)
    net = network(x.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=_HEAD_LR, weight_decay=_DECAY)
    _, roots = np.unique(plan[0][:, 0].numpy(), return_inverse=True)
    checkpoints, losses = {}, []
    for epoch in range(1, max(epochs) + 1):
        opt.zero_grad()
        mass = path_probabilities(net(x).flatten(), *plan)
        if epoch == 1 or epoch in epochs:
            sums = np.bincount(roots, weights=mass.detach().numpy())
            if not np.allclose(sums, 1., atol=1.e-6):
                raise ValueError("Root probability mass changed")
        loss = -(mass * reward).sum()
        if not loss.isfinite():
            raise ValueError("Nonfinite MLP objective")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), _CLIP, error_if_nonfinite=True)
        opt.step()
        losses.append(float(loss.detach()))
        if epoch in epochs:
            with torch.no_grad():
                if heldout is None:
                    checkpoints[epoch] = {k: v.clone() for k, v in net.state_dict().items()}
                else:
                    checkpoints[epoch] = net(heldout).flatten()
    return checkpoints, losses


def _out_of_fold(x, plan, returns, nodes, leaves, question_count, epochs, seed):
    """Each checkpoint gets one held-out logit per node. Never split a question's paths."""
    active = np.unique(nodes)
    if len(active) == 1:
        # Tiny archive fixtures cannot train an independent fold. A label-free
        # constant prior is permitted only for panels smaller than five questions.
        if question_count >= FOLDS:
            raise ValueError("Need at least two eligible questions for cross-fitting")
        return {e: x.new_zeros(len(x)) for e in epochs}
    rng = np.random.default_rng(seed)
    split = rng.permutation(question_count) % FOLDS
    if len(np.unique(split[active])) == 1:
        # In sparse fixtures, holes in the original numbering can put all
        # eligible questions in one fold. Preserve the full-panel split otherwise.
        split[active] = rng.permutation(len(active)) % FOLDS
    result = {e: x.new_full((len(x),), float("nan")) for e in epochs}
    paths, actions, mask = plan
    X = x.numpy()
    for fold in np.unique(split[active]):
        train = split[nodes] != fold
        use = split[leaves] != fold
        # Match the original experiment's NumPy float64 moments on training
        # nodes only. Never estimate moments from the held-out nodes.
        z = X[train].astype(np.float64)
        mean, std = z.mean(0), z.std(0)
        std[std < 1.e-9] = 1.
        fit_x = torch.from_numpy(((z - mean) / std).astype(np.float32))
        del z
        heldout = torch.from_numpy(((X[~train].astype(np.float64) - mean) / std).astype(np.float32))
        keep = mask[use]
        indices = torch.from_numpy(np.cumsum(train) - 1)[paths[use]].masked_fill(~keep, 0)
        subset = (indices, actions[use], keep)
        reward = returns[use] / len(np.unique(leaves[use]))
        scores, _ = _fit_mlp(fit_x, subset, reward, epochs, seed, heldout)
        for e in epochs:
            result[e][~train] = scores[e]
    if not all(t.isfinite().all() for t in result.values()):
        raise ValueError("Missing or nonfinite held-out logits")
    return result


def _fit_threshold(context, scores, plan, reward):
    from .policy import path_probabilities

    center = context.mean(0)
    spread = context.std(0, unbiased=False).clamp_min(1.e-6)
    coef = context.new_zeros(8, requires_grad=True)
    opt = torch.optim.AdamW([coef], lr=_GATE_LR, weight_decay=_DECAY)
    for _ in range(THRESHOLD_EPOCHS):
        opt.zero_grad()
        t = shift(context, center, spread, coef)
        mass = path_probabilities(scores - t, *plan)
        loss = -(mass * reward).sum() + _PENALTY * t.square().mean()
        if not loss.isfinite():
            raise ValueError("Nonfinite threshold objective")
        loss.backward()
        torch.nn.utils.clip_grad_norm_([coef], _CLIP, error_if_nonfinite=True)
        opt.step()
    return dict(center=center, spread=spread, coef=coef.detach())


def fit_heads(x, context, plan, returns, node_questions, leaf_questions, question_count, epochs, seed):
    """Fit all requested epochs in one pass per fold and one full-data pass.

    Inputs are standardized float32 hidden states and precommit features. Each
    float64 return already includes its question's inverse root count. Average
    over eligible questions locally to each fold, excluding empty questions.
    """
    epochs = tuple(epochs)
    if (not epochs or any(type(e) is not int or e < 1 for e in epochs)
            or len(set(epochs)) != len(epochs)):
        raise ValueError("Expected distinct positive checkpoint epochs")
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)
        plan, nodes, leaves = _validate(x, context, plan, returns, node_questions,
                                       leaf_questions, question_count)
        x, context, returns = x.detach(), context.detach(), returns.detach()
        reward = returns / len(np.unique(leaves))
        with torch.random.fork_rng(devices=[]):
            scores = _out_of_fold(x, plan, returns, nodes, leaves, question_count, epochs, seed)
            weights, losses = _fit_mlp(x, plan, reward, epochs, seed)
            checkpoints = {e: dict(weights=weights[e], **_fit_threshold(context, scores[e], plan, reward))
                           for e in epochs}
        return checkpoints, losses
    finally:
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)

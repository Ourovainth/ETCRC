"""Model selection shared by setup, workers and training."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS = json.loads((ROOT/'configs/models.json').read_text())


def runtime_path(model):
    return ROOT/'configs'/f'runtime.{model}.local.json'


def resolve_runtime(rt, model):
    profile = MODELS[model]
    if rt.get('model_profile', model) != model or rt['revision'] != profile['revision']:
        raise ValueError(f'Expected {profile["repo"]} at {profile["revision"]}')
    return dict(rt, model_profile=model, output_dir=str(Path(rt['output_dir'])/model))


def protocol(rt):
    cfg = json.loads((ROOT/'configs/protocol.json').read_text())
    if 'model_profile' in rt:
        profile = MODELS[rt['model_profile']]
        if profile['token_profile'] != 'qwen3' or rt['revision'] != profile['revision']:
            raise ValueError('Incompatible model profile')
        cfg.update(model=profile['repo'], model_profile=profile)
        cfg['training']['hidden_dimension'] = profile['hidden_size']
    return cfg


def execution_settings(rt, method, existing=None):
    """Preserve the engine of legacy directories. New profiled runs use the release settings."""
    settings = json.loads((ROOT/'configs/execution.json').read_text())
    if not rt.get('model_profile') or method not in settings:
        return None
    prior = existing.get('executor') if existing is not None else None
    default = 'reference' if existing is not None and prior is None else 'batched'
    mode = rt.get('execution_mode', default)
    if mode not in ('reference', 'batched'):
        raise ValueError('Expected reference or batched execution_mode')
    if mode == 'reference':
        return None
    executor = dict(settings[method], version=settings['version'])
    size_key = 'tree_batch_size' if method == 'FullHiddenLinearTree' else method.lower()+'_batch_size'
    size = rt.get(size_key, (prior or executor)['batch_size'])
    if type(size) is not int or not 1 <= size <= executor['batch_size']:
        raise ValueError(f"Invalid {method} batch size: {size}")
    return dict(executor, batch_size=size)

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


PAPER_DIR = ROOT / 'configs' / 'paper'
PAPER_MODELS = json.loads((PAPER_DIR / 'models.json').read_text())


def paper_config(runtime, model_key, profile='eval_ratio06_b16384'):
    """Resolve only declared paper profiles. Legacy ratio06 runs keep their namespace."""
    contract = json.loads((PAPER_DIR/'protocol.json').read_text())
    from .paper_transition import check_contract
    check_contract(contract)
    limits = contract['profiles'][profile]
    model = PAPER_MODELS[model_key]
    if runtime['revision'] != model['revision'] or runtime.get('model_profile', model_key) != model_key:
        raise ValueError('Paper model/revision mismatch')
    audit = next(r for r in json.loads((PAPER_DIR/'references/tokenizer_audit_2026-12-11.json').read_text())
                 if r['model'] == model['repo'] and r['revision'] == model['revision'])
    cfg = json.loads((ROOT/'configs/protocol.json').read_text())
    sr = {k: v[0] for k, v in audit['etcrc_forms'].items() if len(v) == 1}
    if len(set(sr.values())) != 18:
        raise ValueError('Invalid SR18 audit')
    cfg.update(stage_profile=profile, paper_version='0.2', model=model['repo'], model_key=model_key,
               model_profile=model, sr18=sr, think_ratio=limits['think_ratio'],
               force_think_close=limits.get('force_think_close', True), context=limits['max_model_len'],
               formal_main_budget=limits['max_main_new_tokens'], seed=contract['repeats']['engine_seeds'][0],
               cgrs_ids=sorted(int(k) for k in audit['cgrs_public_id_decodes']),
               source={'eos_ids': model['eos_ids'], 'close_think_id': model['close_think_id'],
                       'trigger_ids':sorted(sr.values())})
    cfg['collection']['depth'] = 4 if model_key == 'qwen3-8b' else 3
    cfg['training'].pop('validation_epsilon', None)
    cfg['training']['hidden_dimension'] = model['hidden_size']
    return cfg

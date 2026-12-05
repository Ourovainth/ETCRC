import hashlib

import json

import math

import os

from pathlib import Path

FEATURE_KEYS = frozenset({
    'candidate_token_id', 'candidate_probability_q', 'trigger_probability_mass_q',
    'q_entropy_nats', 'q_support_size', 'top1_probability', 'top2_probability',
    'probability_margin', 'candidate_rank_q', 'candidate_raw_logit', 'raw_logit_margin',
    'generated_tokens_before_candidate', 'remaining_token_budget', 'budget_used_fraction',
    'previous_trigger_count', 'tokens_since_previous_trigger', 'previous_trigger_token_id',
    'previous_same_trigger_count', 'previous_triggers_in_128_tokens', 'thinking_already_closed'})

def encoded(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)

def identity(*parts):
    return hashlib.sha256(encoded(parts).encode()).hexdigest()[:24]

def file_sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w', encoding='utf-8') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
        stream.flush(); os.fsync(stream.fileno())
    temp.replace(path)

def validate_features(features):
    if set(features) != FEATURE_KEYS:
        raise ValueError('Feature schema mismatch; outcome/future fields are prohibited')
    if any(type(v) not in (int, float, bool) or not math.isfinite(v) for v in features.values()):
        raise ValueError('Features must be finite numeric prefix information')
    if not 0 <= features['budget_used_fraction'] < 1 or features['remaining_token_budget'] < 1:
        raise ValueError('Invalid precommit budget features')

def prefix_archive(archive, length):
    """CPU views of ONLY the prefix; restore_dynamic_cache copies logical slices."""
    if archive.get('format') != 'etcrc-full-dynamic-cache-v1' or type(length) is not int or length < 1:
        raise ValueError('Invalid cache prefix request')
    for row in archive['layers']:
        if any(t.shape[-2] < length for t in row.values()):
            raise ValueError('Requested prefix exceeds saved cache')
    return {'format': archive['format'], 'layers': [
        {name: tensor[:, :, :length, :] for name, tensor in row.items()} for row in archive['layers']]}

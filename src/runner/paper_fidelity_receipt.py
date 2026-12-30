"""Bind campaign baseline outputs to their on-site CPU acceptance evidence."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import tempfile
import uuid

from .paper_store import atomic, canonical, check_host, csv_rows, digest, file_hash, lock, put, read
from .profiles import PAPER_MODELS, ROOT

BASELINES = frozenset(('Vanilla', 'NoThinking', 'TALE-EP', 'DEER', 'CGRS'))


@lru_cache(maxsize=1)
def _methods():
    return {(r['model_key'], r['config_id']): r['method'] for r in csv_rows('RUN_MATRIX.csv')}


def shard_method(identity):
    return _methods().get((identity['model_key'], identity['config_id']))


def _checked_record(folder):
    raw=(folder/'record.json').read_bytes()
    h=hashlib.sha256(raw).hexdigest()
    sums=(folder/'SHA256SUMS').read_bytes()
    if sums!=f'{h}  record.json\n'.encode():
        raise ValueError(f'Invalid fidelity checksum in {folder}')
    return json.loads(raw), {'record.json':h, 'SHA256SUMS':hashlib.sha256(sums).hexdigest()}


def _matches_fixture(root, live, reference, release):
    # Runtime/package evidence is checked separately against the actual producer.
    fixture = {k:v for k,v in live.items() if k not in ('release_digest','host_digest')}
    fixture['environment'] = reference['environment']
    if fixture == reference:
        return True
    # Sealed runs may contain the preceding release's adapter hashes and toy label.
    # Require its entire original reference, byte for byte, from the approved lock.
    scope = read(ROOT/'release/paper-scope.json').get('four_benchmarks')
    if not scope or release != scope['base_source_digest']:
        return False
    prior = read(Path(root)/'release/lock.json')
    if prior.get('source_digest') != release or digest(prior['inputs']) != release:
        return False
    fixture['environment'] = scope['base_fidelity_environment']
    name = f"release/fidelity/{reference['model_key']}/{reference['method']}/record.json"
    return hashlib.sha256(canonical(fixture)+b'\n').hexdigest() == prior['inputs'].get(name)


def _validate_record(root,folder,reference,host_record,host,model,method,release):
    live,hashes=_checked_record(folder)
    profile=PAPER_MODELS[model]
    if (live.get('release_digest')!=release or live.get('host_digest')!=host or live.get('status')!='passed_cpu_fixtures'
            or (live.get('model_key'),live.get('method'),live.get('model_revision'))!=(model,method,profile['revision'])
            or any(live.get(k)!=profile[k] for k in ('template_sha256','tokenizer_sha256'))
            or not live.get('golden_fixtures') or not live.get('adapter_sha256')
            or not isinstance(live.get('environment'),dict)
            or not all(isinstance(live['environment'].get(k),str) and live['environment'][k] for k in reference['environment'])
            or not _matches_fixture(root,live,reference,release)):
        raise ValueError(f'Failed or incompatible live fidelity record for {model} {method}')
    env=host_record.get('environment',{})
    for pkg,version in dict(env.get('packages',{}),python=env.get('python')).items():
        if version and pkg in live['environment'] and live['environment'][pkg].split('+')[0]!=version.split('+')[0]:
            raise ValueError(f'Live fidelity {pkg} differs from producer host')
    return hashes


def _reference(rel):
    reference,_=_checked_record(ROOT/rel)
    for name,h in reference['adapter_sha256'].items():
        if file_hash(ROOT/name)!=h:
            raise ValueError(f'Stale fidelity adapter hash for {name}')
    return reference


def live_fidelity(root,model,method,release,hosts):
    """Validate the live record against the shipped scientific fixtures and actual adapter source."""
    if method not in BASELINES:
        return {}
    if model not in PAPER_MODELS or not release:
        raise ValueError('Unknown baseline fidelity identity')
    hosts=set(hosts)
    if not hosts:raise ValueError('Missing baseline fidelity producer host')
    rel=Path('release/fidelity')/model/method
    reference=_reference(rel)
    out={}
    for host in sorted(hosts):
        host_record=check_host(root,host,release,model)
        hashes=_validate_record(root,Path(root)/rel/host,reference,host_record,host,model,method,release)
        out.update({str(rel/host/k):v for k,v in hashes.items()})
    return out


def verify_fidelity(root,model,method,release,hosts,seal):
    hashes=live_fidelity(root,model,method,release,hosts)
    if hashes!=seal.get('fidelity_file_sha256',{}):
        raise ValueError('Missing or changed sealed fidelity dependency')
    return hashes


def ensure_fidelity(root,runtime,model,method,release):
    """Run once per producer host, model and baseline and publish both files together."""
    if method not in BASELINES or model not in PAPER_MODELS:raise ValueError('Unknown baseline fidelity identity')
    rel=Path('release/fidelity')/model/method
    host=runtime['_host_digest']
    host_record=check_host(root,host,release,model)
    folder=Path(root)/rel/host
    folder.parent.mkdir(parents=True,exist_ok=True)
    with lock(folder.parent/(host+'.lock')):
        reference=_reference(rel)
        if folder.exists():
            _validate_record(root,folder,reference,host_record,host,model,method,release)
        else:
            from .paper_fidelity import report
            with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
                source=Path(tmp)/model/method
                try:
                    report(runtime,model,method,tmp)
                    rec,_=_checked_record(source)
                    put(source/'record.json',dict(rec,release_digest=release,host_digest=host))
                    atomic(source/'SHA256SUMS',(file_hash(source/'record.json')+'  record.json\n').encode())
                    _validate_record(root,source,reference,host_record,host,model,method,release)
                except Exception:
                    if source.exists():
                        failed=folder.parent/'failures'/host
                        failed.mkdir(parents=True,exist_ok=True)
                        source.rename(failed/uuid.uuid4().hex)
                    raise
                source.rename(folder)
        return read(folder/'record.json')

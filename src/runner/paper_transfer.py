"""Portable immutable campaign deliveries. All object locators are bundle-relative."""
import fcntl
import hashlib
import json
import os
import re
import shutil
import socket
import stat
import tempfile
import uuid
from pathlib import Path, PurePosixPath

from .paper_repeats import seed_for_repeat


def _plain(name):
    if not isinstance(name, str) or not name or any(ord(c) < 32 for c in name) or '\\' in name:
        raise ValueError(f'invalid relative path {name!r}')
    p = PurePosixPath(name)
    if p.is_absolute() or str(p) != name or any(x in ('.', '..') for x in name.split('/')) or ':' in p.parts[0]:
        raise ValueError(f'invalid relative path {name!r}')
    return p


def _path(root, name):
    p = root
    for component in _plain(name).parts:
        p /= component
        if p.is_symlink():
            raise ValueError(f'links are not portable: {p}')
    return p


def _walk(root, name):
    path = _path(root, name)
    mode = path.lstat().st_mode
    if stat.S_ISREG(mode):
        yield name
    elif stat.S_ISDIR(mode):
        for child in sorted(path.iterdir()):
            yield from _walk(root, f'{name}/{child.name}')
    else:
        raise ValueError(f'non-regular object {name}')


def _digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        while block := f.read(1024 * 1024):
            h.update(block)
    return h.hexdigest()


def _write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')


def _read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _items(file):
    with file.open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def _allowed(name):
    first = _plain(name).parts[0]
    if first.startswith('.') or first in {'reports', 'receipts', 'conflicts'}:
        raise ValueError(f'coordinator-only destination {name}')


def _sums(manifest, manifest_hash):
    return ''.join([f'{manifest_hash}  bundle.json\n'] +
                   [f'{v["sha256"]}  payload/{k}\n' for k, v in sorted(manifest['objects'].items())])


def _inspect(bundle, release_digest, campaign_id):
    if bundle.is_symlink() or any(p.is_symlink() for p in bundle.parents):
        raise ValueError('link in bundle location')
    if set(x.name for x in bundle.iterdir()) != {'payload', 'bundle.json', 'SHA256SUMS'}:
        raise ValueError('unexpected or missing bundle members')
    for name in ('bundle.json', 'SHA256SUMS'):
        if not stat.S_ISREG(_path(bundle, name).lstat().st_mode):
            raise ValueError('invalid metadata file')
    manifest = _read(bundle / 'bundle.json')
    if (manifest['schema'], manifest['campaign_id'], manifest['release_digest']) != (
            'etcrc-delivery-v2', campaign_id, release_digest):
        raise ValueError('campaign, release or schema mismatch')
    actual = {str(PurePosixPath(x).relative_to('payload')) for x in _walk(bundle, 'payload')}
    objects = manifest['objects']
    if not actual or actual != set(objects):
        raise ValueError('incomplete bundle object inventory')
    for name, meta in objects.items():
        _allowed(name)
        path = bundle / 'payload' / name
        if meta != {'locator': 'payload/'+name, 'bytes': path.stat().st_size, 'sha256': _digest(path)}:
            raise ValueError(f'object checksum or locator mismatch: {name}')
    checksum = _digest(bundle / 'bundle.json')
    if (bundle / 'SHA256SUMS').read_text() != _sums(manifest, checksum):
        raise ValueError('SHA256SUMS mismatch')
    if any(u.get('identity',{}).get('campaign_id',u.get('identity',{}).get('campaign',campaign_id))!=campaign_id
           or u.get('identity',{}).get('release_digest',release_digest)!=release_digest for u in manifest['units']):
        raise ValueError('wrong shard campaign')
    if _dependencies(bundle/'payload',objects,campaign_id=campaign_id,release_digest=release_digest)!=manifest['dependencies']:
        raise ValueError('dependency inventory mismatch')
    if _units(bundle / 'payload', objects) != manifest['units']:
        raise ValueError('unit inventory mismatch')
    return manifest, checksum


def _fit_dependencies(root,name,fit,require):
    """Bind the fit to its matrix archive. Verify the exact ordered view digests at both ends."""
    from .paper_store import contract,csv_rows,digest,matrix_path
    p=PurePosixPath(name)
    rows=[r for r in csv_rows('RUN_MATRIX.csv') if r['method']=='ETCRC' and
          matrix_path(PurePosixPath('.'),r['controller_dir'])/'fit/models.json'==p]
    if len(rows)!=1:raise ValueError(f'unknown controller matrix placement: {p}')
    row=rows[0]
    spec=contract()
    archive=PurePosixPath(matrix_path(Path('.'),row['train_archive']))
    depth=int(row['train_depth'])
    families={'full_hidden':'FullHidden','cheap':'Cheap','pca32_hidden':'PCA32','pca32_hidden_plus_cheap':'PCA32+Cheap'}
    family=families[row['feature_family']]
    if (fit['model_key'],fit['revision'],fit['family'],fit['depth'],fit['prep_file'])!=(
            row['model_key'],row['audited_revision'],family,depth,'prep.npz'):
        raise ValueError('fit identity differs from matrix')
    def source(base,rel,h=None):
        require(name,base,rel,h)
        return _read(_path(root,str(base/rel)))
    manifest=source(archive,'manifest.json')
    version=digest(manifest)
    ids=manifest['ids']
    if (fit.get('release_digest')!=manifest['release_digest'] or version!=fit['version'] or digest(ids)!=spec['panels']['train_ids_sha256']
            or manifest['panel_sha256']!=spec['panels']['train_rows_sha256']
            or (manifest['model_key'],manifest['revision'],manifest['depth'])!=(fit['model_key'],fit['revision'],int(archive.name[1:]))):
        raise ValueError('fit archive differs from frozen training identity')
    training=source(p.parent,'training.json',fit['training_sha256'])
    from .paper_collection_proof import producer_digest
    producer_checks=training.get('producer_sha256',[])
    if len(producer_checks)!=len(ids):raise ValueError('Missing fit collection producer receipts')
    checks=training['view_sha256']
    if len(checks)!=len(ids) or fit['inputs']!=digest([version,checks,producer_checks,depth,family,spec['training']['seed']]):
        raise ValueError('changed fit training view identity')
    for i,(qid,h) in enumerate(zip(ids,checks,strict=True)):
        receipt=source(archive,f'{i:04d}/result.json')
        if (receipt['version'],receipt['question_id'],receipt['views'][f'k{depth}'])!=(version,qid,h):
            raise ValueError('changed fit view receipt')
        if producer_digest(receipt)!=producer_checks[i]:
            raise ValueError('Changed fit producer receipt')
        require(name,archive,f'views/k{depth}/{i:04d}.json',h)
    if family.startswith('PCA32'):
        base=archive/'transforms'/f'k{depth}'
        h=fit['shared_pca_sha256']
        if not isinstance(h,str) or not re.fullmatch('[0-9a-f]{64}',h):raise ValueError('missing shared PCA32 digest')
        require(name,base,'pca32.npz',h)
        if source(base,'identity.json')!=dict(source=digest([version,checks,depth]),sha256=h):
            raise ValueError('wrong shared PCA32 identity')


def _dependencies(root,objects,*,campaign_id,release_digest,collection_cache=None,scan=None,discover=False):
    """Verify scientific objects at their declared locator, independently of the transport hashes."""
    deps={}
    if collection_cache is None:collection_cache={}
    def require(owner,base,rel,h=None):
        name=str(base/_plain(rel))
        if name not in objects and discover:
            source=_path(root,name)
            if not source.is_file():raise ValueError(f'missing or changed dependency for {owner}: {name}')
            deps.setdefault(owner,{})[name]=h
            return
        if name not in objects or (h is not None and objects[name]['sha256']!=h):
            raise ValueError(f'missing or changed dependency for {owner}: {name}')
        deps.setdefault(owner,{})[name]=objects[name]['sha256']
    for name in sorted(objects if scan is None else scan):
        p=_plain(name)
        parts=p.parts
        if parts[0]=='collection':
            from .paper_collection_proof import CollectionProof
            if len(parts)<4:raise ValueError('Invalid collection placement')
            archive=PurePosixPath(*parts[:3])
            manifest_path=archive/'manifest.json'
            if p!=manifest_path:require(name,archive,'manifest.json')
            if archive not in collection_cache:
                m=_read(_path(root,str(manifest_path)))
                if (m['model_key'],f"k{m['depth']}")!=(parts[1],parts[2]):
                    raise ValueError('Wrong collection archive placement')
                collection_cache[archive]=CollectionProof(root,m,campaign_id,release_digest)
            proof=collection_cache[archive]
            if 'carriers' in parts:
                i=parts.index('carriers')
                if len(parts)<i+3:raise ValueError('Invalid carrier object placement')
                carrier=PurePosixPath(*parts[:i+2])
                if p!=carrier/'receipt.json':require(name,carrier,'receipt.json')
        if p.suffix!='.json': continue
        data=_read(root/name)
        if not isinstance(data,dict):
            if parts[0]=='collection':raise ValueError('Invalid collection object')
            continue
        hosts=set(data.get('host_digests',[]))
        for obj in (data.get('execution',{}),data.get('task',{}).get('identity',{})):
            if isinstance(obj,dict) and obj.get('host_digest'):hosts.add(obj['host_digest'])
        for h in hosts:
            if not isinstance(h,str) or not re.fullmatch('[a-f0-9]{64}',h):raise ValueError('Invalid host digest')
            require(name,PurePosixPath('release/hosts')/h,'environment.json')
        aux_execution=(parts[0]=='E5_score' and (p.name.startswith('candidate-') or p.name=='answer.json') or
                       parts[0]=='E6_runtime' and p.name=='COMPLETE.json')
        if aux_execution:
            execution=data['execution'];host=execution['host_digest']
            instance=data['summary']['engine_instance'] if parts[0]=='E6_runtime' else execution['engine_instance']
            if data.get('engines')!=[[host,instance]]:raise ValueError('auxiliary engine dependency missing')
        for h,instance in data.get('engines',[]):
            if h not in hosts or not re.fullmatch('[a-f0-9]{32}',instance):raise ValueError('Invalid engine dependency')
            base=PurePosixPath('release/hosts')/h/'prefill'
            checksum=data.get('engine_file_sha256',{}).get(str(base/(instance+'.json')))
            if not isinstance(checksum,str) or not re.fullmatch('[0-9a-f]{64}',checksum):
                raise ValueError('missing engine prefill file checksum')
            require(name,base,instance+'.json',checksum)
            if aux_execution:
                from .paper_prefill_receipt import verify_receipt
                host_record=_read(_path(root,str(base.parent/'environment.json')))
                verify_receipt(_read(_path(root,str(base/(instance+'.json')))),model=parts[1],host=h,instance=instance,
                    kind='natural' if parts[0]=='E5_score' else 'online',concurrency=execution['concurrency'],
                    host_revision=host_record['revision'])
        if p.name=='COMPLETE.json' and ('shards' in parts or parts[0]=='E6_runtime'):
            from .paper_fidelity_receipt import shard_method,verify_fidelity
            if parts[0]=='E6_runtime':
                task=data['task']
                model,method,release=task['model'],task['method'],task['identity']['release_digest']
            else:
                ident=data['identity']
                model,method,release=ident['model_key'],shard_method(ident),ident['release_digest']
            for rel,h in verify_fidelity(root,model,method,release,[h for h,_ in data.get('engines',[])],data).items():
                require(name,PurePosixPath(),rel,h)
        if p.name=='COMPLETE.json':
            for rel,h in {**data.get('files',{}),**data.get('file_sha256',{})}.items():require(name,p.parent,rel,h)
        if parts[0]=='collection' and len(parts)>=4:
            base=PurePosixPath(*parts[:3])
            if p.name=='outcome.json' or 'workers' in parts:
                if p.name=='outcome.json':proof.carrier(data)
                else:proof.worker(data)
                if p.name=='outcome.json' and _plain(data['directory'])!=p.parent.relative_to(base):
                    raise ValueError('Physical carrier placement mismatch')
                producer=data['producer']
                h=producer['host_digest'];uid=producer['engine_instance']
                hosts_dir=PurePosixPath('release/hosts')/h
                require(name,hosts_dir,'environment.json')
                require(name,hosts_dir/'prefill',uid+'.json',producer['prefill_sha256'])
            if p.name=='view.json':
                proof.archive(data)
                for c in data['carriers'].values():
                    if _read(_path(root,str(base/_plain(c['directory'])/'outcome.json')))!=c:
                        raise ValueError('Physical carrier differs from archive')
                    for member in ('tokens.jsonl','receipt.json','outcome.json','completion.txt'):
                        require(name,base,str(_plain(c['directory'])/member))
            if p.name=='COMPLETE.json':
                require(name,p.parent,'view.json',data['view_sha256'])
            if p.name=='result.json':
                from .paper_collection_proof import producers,producer_digest
                original=_read(_path(root,str(p.parent/_plain(data['attempt'])/'view.json')))
                if (data['version']!=proof.version or original['version']!=proof.version
                        or producers(original)!=data.get('producers')):
                    raise ValueError('Collection receipt differs from original carrier provenance')
                index=int(p.parent.name)
                if index<0 or index>=len(proof.ids) or proof.ids[index]!=data.get('question_id'):
                    raise ValueError('Collection result question placement mismatch')
                for k in data['views']:
                    v=_read(_path(root,str(base/'views'/_plain(k)/(p.parent.name+'.json'))))
                    if (v.get('producer_sha256')!=producer_digest(data) or v.get('archive_sha256')!=data['archive_sha256']
                            or v.get('question_id')!=data['question_id'] or v.get('version')!=proof.version
                            or v.get('archive')!=str(p.parent.relative_to(base)/data['attempt']/'view.json')):
                        raise ValueError('Missing or changed dependency for collection view')
                require(name,base,'manifest.json')
                require(name,p.parent,str(_plain(data['attempt'])/'view.json'),data['archive_sha256'])
                for k,h in data['views'].items():require(name,base,str(PurePosixPath('views')/_plain(k)/(p.parent.name+'.json')),h)
            if 'views' in parts:
                if p.suffix=='.json':
                    index=int(p.stem)
                    require(name,base,f'{index:04d}/result.json')
                    require(name,base,data['archive'],data['archive_sha256'])
            if p.name=='receipt.json':
                require(name,p.parent,'outcome.json',data['sha256'])
                for member in ('tokens.jsonl','completion.txt'):
                    require(name,p.parent,member,data['sidecars'][member])
        elif parts[0]=='E6_runtime' and p.name=='COMPLETE.json':
            base=p.parent
            require(name,PurePosixPath(*parts[:2]),'hardware.json')
        elif parts[0]=='E5_score':
            base=PurePosixPath(*parts[:2])
            if p.name=='selected.json' and 'candidate_sha256' in data:
                for rel,h in data['candidate_sha256'].items():require(name,p.parent,rel,h)
                require(name,p.parent,'identity.json')
                require(name,p.parent,'pool.json')
            if p.name=='COMPLETE.json' and 'paired' in parts:
                require(name,base,'panel/selected.json')
        else:
            base=p.parent
        if p.name=='selected.json' and 'validation_seals' in data:
            for rel,h in data['validation_seals'].items():require(name,PurePosixPath(),rel,h)
            require(name,p.parent,'models.json',data['fit_sha256'])
        if parts[0]=='controllers' and p.name=='models.json':
            _fit_dependencies(root,name,data,require)
            require(name,p.parent,data['prep_file'],data['prep_sha256'])
            require(name,p.parent,'training.json',data['training_sha256'])
        def walk(v):
            if isinstance(v,dict):
                if 'file' in v and 'sha256' in v:
                    require(name,base,v['file'],v['sha256'])
                for child in v.values():walk(child)
            elif isinstance(v,list):
                for child in v:
                    if isinstance(child,(dict,list)):walk(child)
        walk(data)
    return deps


def _units(root, objects):
    units = []
    # A sealed online shard is the smallest transportable online unit.
    for name in sorted(objects):
        parts = _plain(name).parts
        if 'shards' in parts:
            i = parts.index('shards')
            if len(parts) <= i+2 or not re.fullmatch(r's\d{4,}', parts[i+1]):
                raise ValueError(f'invalid shard path {name}')
            base = '/'.join(parts[:i+2])+'/'
            if base+'COMPLETE.json' not in objects:
                raise ValueError(f'unsealed shard {base}')
        if not name.endswith('/COMPLETE.json'):
            continue
        base = name[:-len('COMPLETE.json')]
        unit = {'path':base.rstrip('/'), 'seal_sha256':objects[name]['sha256']}
        if 'shards' in parts:
            required = ['expected_keys', 'answers', 'calls', 'grades', 'errors','events','executions']
            for kind in required:
                if base+kind+'.jsonl' not in objects:
                    raise ValueError(f'missing shard {kind} in {base}')
            from .paper_cells import check_seal
            seal=check_seal(root/base)
            ident=seal['identity']
            expected_seed=seed_for_repeat(ident['repeat'])
            if ident.get('engine_seed')!=expected_seed:
                raise ValueError('shard seed does not match its repeat')
            if (int(parts[i+1][1:])!=seal['shard_id'] or parts[i-1]!=f"r{ident['repeat']:02d}"
                    or parts[1]!=ident['model_key'] or parts[2]!=ident['config_id']
                    or ('test' in parts and parts[i-2]!=ident['dataset'])):
                raise ValueError(f'shard path does not match sealed assignment: {base}')
            expected=_items(root/(base+'expected_keys.jsonl'))
            grades=_items(root/(base+'grades.jsonl'))
            if any(g.get('repeat')!=ident['repeat'] for g in grades):
                raise ValueError(f'grade repeat mismatch: {base}')
            unit.update(expected_keys=expected,actual_answers=len(grades),identity=ident)
        elif parts[0]=='E6_runtime':
            data=_read(root/name); task=data['task']
            if list(parts[1:-1])!=[task['model'],task['method'],f"c{task['concurrency']:02d}",f"r{task['repeat']:02d}"]:
                raise ValueError('E6 block placement mismatch')
            unit.update(identity=task['identity'],repeat=task['repeat'],requested_load=task['concurrency'],actual_answers=50)
            files=data['files']
            answers=[k for k in files if k.endswith('/answers.json')]
            timing=[k for k in files if k.endswith('/timing.json')]
            if len(answers)!=1 or len(timing)!=1 or not any(k.endswith('/warmup.json') for k in files):
                raise ValueError('E6 incomplete block')
            ident=task['identity']
            ck=ident['checkpoint_sha256']
            if (task['model'] not in ('qwen3-8b','qwen3-32b') or not ident.get('campaign') or not ident.get('release_digest')
                    or (not isinstance(ck,str) or len(ck)!=64 if task['method']=='ETCRC' else ck is not None)
                    or _read(root/parts[0]/parts[1]/'hardware.json')!=task['hardware']):
                raise ValueError('wrong E6 identity or hardware')
            from .paper_audits import verify_timing_payload
            verify_timing_payload(root/name,data)
        elif parts[0]=='E5_score' and 'paired' in parts:
            d=_read(root/name)
            expected_seed=seed_for_repeat(d['repeat'])
            if parts[-2]!=d['checkpoint_key'] or parts[-3]!=f"r{d['repeat']:02d}" or set(d['files'])!={'A/answer.json','S/answer.json','A/grade.json','S/grade.json'}:
                raise ValueError('invalid paired arm assignment')
            for arm in ('A','S'):
                ans=_read(root/(base+arm+'/answer.json'));grade=_read(root/(base+arm+'/grade.json'))
                unit.update(identity=ans['identity'],repeat=d['repeat'],checkpoint_key=d['checkpoint_key'],actual_answers=2)
                if (ans['seed']!=expected_seed or ans['arm']!=arm or ans['checkpoint_key']!=d['checkpoint_key'] or ans['repeat']!=d['repeat']
                     or grade['answer_sha256']!=d['files'][arm+'/answer.json'] or grade['correct']!=d[arm+'_correct']
                     or ans['G_main']!=d[arm+'_tokens']):
                    raise ValueError('inconsistent E5 arm records')
        units.append(unit)
    seen=set()
    for u in units:
        for k in u.get('expected_keys',[]):
            key=json.dumps(k,sort_keys=True,separators=(',',':'))
            if key in seen:raise ValueError('duplicate scientific key in submitted shards')
            seen.add(key)
    return units


def export_bundle(root, bundle, paths, *, release_digest, campaign_id, host=None, attempt=None):
    root, bundle = Path(root).absolute(), Path(bundle).absolute()
    if not release_digest or not campaign_id or root.is_symlink() or bundle.is_relative_to(root):
        raise ValueError('require campaign identity and an outbound destination outside campaign root')
    if bundle.exists() or bundle.is_symlink():
        raise FileExistsError(bundle)
    names = sorted({name for p in paths for name in _walk(root, str(p))})
    bundle.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=bundle.parent))
    try:
        objects = {}
        pending=set(names)
        collection_cache={}
        while pending:
            wave=sorted(pending)
            for name in wave:
                _allowed(name)
                target = tmp/'payload'/name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(_path(root, name), target)
                objects[name] = {'locator':'payload/'+name, 'bytes':target.stat().st_size, 'sha256':_digest(target)}
            need=_dependencies(root,objects,campaign_id=campaign_id,release_digest=release_digest,collection_cache=collection_cache,scan=wave,discover=True)
            pending={x for group in need.values() for x in group if x not in objects}
        names=sorted(objects)
        snapshot_units=_units(tmp/'payload',objects)
        manifest = dict(schema='etcrc-delivery-v2', campaign_id=campaign_id, release_digest=release_digest,
                        host=host or socket.gethostname(), attempt=attempt or uuid.uuid4().hex,
                        objects=objects, dependencies=_dependencies(tmp/'payload',objects,campaign_id=campaign_id,release_digest=release_digest), units=snapshot_units,
                        error_files=[n for n in names if n.endswith(('errors.jsonl','interrupted.json')) or '/error-' in n],
                        received_scientific_keys=sum(len(u.get('expected_keys',[])) for u in snapshot_units),
                        completed_units=len(snapshot_units),scope='selected-artifacts')
        _write(tmp/'bundle.json', manifest)
        (tmp/'SHA256SUMS').write_text(_sums(manifest, _digest(tmp/'bundle.json')))
        _inspect(tmp, release_digest, campaign_id)
        tmp.rename(bundle)
        return manifest
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _recover(root):
    journal=_path(root,'.import-journal.json')
    if not journal.exists():return
    log=_read(journal)
    for name,h in reversed(list(log['new'].items())):
        p=_path(root,name)
        if p.exists():
            if not p.is_file() or _digest(p)!=h:
                raise ValueError(f'interrupted import changed externally: {p}')
            p.unlink()
    journal.unlink()


def import_bundle(bundle, root, *, release_digest, campaign_id):
    bundle, root = Path(bundle).absolute(), Path(root).absolute()
    if root.is_symlink() or any(p.is_symlink() for p in root.parents):
        raise ValueError('link in campaign destination')
    root.mkdir(parents=True, exist_ok=True)
    lock_file=_path(root,'release/lock.json')
    if lock_file.exists() and _read(lock_file).get('source_digest')!=release_digest:
        raise ValueError('receiving campaign uses a different release lock')
    manifest, h = _inspect(bundle, release_digest, campaign_id)
    if 'release/lock.json' in manifest['objects'] and _read(bundle/'payload/release/lock.json').get('source_digest')!=release_digest:
        raise ValueError('bundle lock does not match release digest')
    # Copy through private staging, then verify again before publishing any file.
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        staged = Path(tmp)/'archive'
        shutil.copytree(bundle, staged, symlinks=True)
        if _inspect(staged, release_digest, campaign_id)[1] != h:
            raise ValueError('bundle changed during transfer')
        with _path(root, '.import.lock').open('a+b') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            _recover(root)
            for u in manifest['units']:
                ident=u.get('identity',{})
                ck=ident.get('checkpoint_sha256')
                parts=PurePosixPath(u['path']).parts
                if ck and parts[0] in ('E5_score','E6_runtime'):
                    from .paper_store import resolve_config,matrix_path
                    row=resolve_config(parts[1],'tree')
                    fit=matrix_path(Path('.'),row['controller_dir'])/'fit'
                    def combined(rel):
                        name=str(rel)
                        return _path(staged/'payload' if name in manifest['objects'] else root,name)
                    selection=_read(combined(fit/'selected.json'))
                    winner=selection['checkpoint']
                    if (selection['release_digest']!=release_digest or winner['sha256']!=ck
                            or winner['file']!=f"e{selection['selected_epoch']}.pt" or _digest(combined(fit/winner['file']))!=ck):
                        raise ValueError('auxiliary delivery does not match main selected controller')
                if ck:
                    delivered=any(n.startswith('controllers/') and n.endswith('.pt') and m['sha256']==ck for n,m in manifest['objects'].items())
                    received=any(p.is_file() and not p.is_symlink() and _digest(p)==ck for p in _path(root,'controllers').glob('*/*/fit/*.pt'))
                    if not delivered and not received:raise ValueError('missing parent controller checkpoint: '+ck)

            new, same, conflicts = [], [], []
            for name, obj in manifest['objects'].items():
                dest = _path(root, name)
                if not dest.exists():
                    new.append(name)
                elif dest.is_file() and _digest(dest) == obj['sha256']:
                    same.append(name)
                else:
                    conflicts.append(name)
            # Two different physical shard directories may also claim the same scientific key.
            for unit in manifest['units']:
                if 'expected_keys' not in unit:continue
                unitpath=_path(root,unit['path'])
                incoming={r['question_id'] for r in unit['expected_keys']}
                if not unitpath.parent.exists():continue
                for other in unitpath.parent.iterdir():
                    if other==unitpath:continue
                    if other.is_symlink():raise ValueError('link in received shard collection')
                    other_seal=_path(root,str((other/'COMPLETE.json').relative_to(root)))
                    if other_seal.is_file() and _read(other_seal).get('identity')==unit['identity']:
                        other_expected=_path(root,str((other/'expected_keys.jsonl').relative_to(root)))
                        if incoming.intersection(r['question_id'] for r in _items(other_expected)):
                            conflicts.extend([unit['path'],str(other.relative_to(root))])
            if conflicts:
                quarantine = _path(root, f'conflicts/{h}')
                quarantine.parent.mkdir(exist_ok=True)
                if not quarantine.exists():
                    staged.rename(quarantine)
                case=_path(root,f'conflicts/{h}.json')
                _write(case,dict(conflicts=conflicts,bundle_sha256=h))
                return dict(status='conflict', conflicts=conflicts, retained=str(quarantine))
            receipt = _path(root, f'receipts/{h}.json')
            receipt.parent.mkdir(exist_ok=True)
            # Directory creation and path type checks precede publication. Keep a durable
            # undo journal until the receipt is installed. Only previously absent files
            # are ever linked into the receiving campaign.
            for name in new:
                _path(root,name).parent.mkdir(parents=True,exist_ok=True)
            entries={n:manifest['objects'][n]['sha256'] for n in new}
            if not receipt.exists():entries[str(receipt.relative_to(root))]=h
            journal=_path(root,'.import-journal.json')
            jtmp=staged/'journal.json'
            _write(jtmp,dict(new=entries))
            with jtmp.open('rb') as f:os.fsync(f.fileno())
            os.replace(jtmp,journal)
            try:
                for name in sorted(new,key=lambda k:(k.endswith('COMPLETE.json'),k)):
                    os.link(staged/'payload'/name,_path(root,name))
                if not receipt.exists():os.link(staged/'bundle.json',receipt)
                elif _digest(receipt)!=h:raise ValueError('receipt checksum mismatch')
                journal.unlink()
            except BaseException:
                _recover(root)
                raise
            return dict(status='accepted',added=len(new),unchanged=len(same),receipt=str(receipt))

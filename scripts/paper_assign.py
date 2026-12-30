"""Write deterministic site manifests for paper.py. No commands are executed."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from runner.paper_store import canonical, contract, csv_rows, digest, file_hash, lock, once, safe_id
from runner.paper_repeats import REPEATS
from runner.paper_campaign import SIZES
from runner.profiles import PAPER_MODELS

CLI_METHOD = {'ETCRC':'tree','AlwaysSuppress':'as','RandomSuppress-0.5':'random','Vanilla':'vanilla',
              'TALE-EP':'tale','DEER':'deer','CGRS':'cgrs','NoThinking':'nothinking'}
DATASETS = tuple(SIZES)


def jobs(stage, model=None):
    rows = {r['config_id']:r for r in csv_rows('RUN_MATRIX.csv') if not model or r['model_key']==model}
    cells = []
    if stage=='test':
        for config,r in rows.items():
            method = CLI_METHOD[r['method']]
            extra = (['--feature',r['feature_family'],'--depth',r['train_depth'],'--test-only'] if method=='tree' else [])
            if r['experiment_owner']=='E4': extra.append('--e4')
            if tuple(map(int,r['test_repeat_ids'].split('|'))) != REPEATS:
                raise ValueError('Invalid test repeat IDs')
            for ds in DATASETS:
                for repeat in REPEATS:
                    opts = ['--dataset',ds,'--repeat',str(repeat)]
                    cells.append((r['model_key'],config,ds,repeat,None,int(r[ds]),[method,*extra,*opts],r['online_profile']))
    else:
        for a in csv_rows('AUXILIARY_MATRIX.csv'):
            m = a['model_key']
            if model and model!=m: continue
            if stage=='validation' and a['task_kind']=='validate':
                config,epoch = a['variant'].rsplit('__e',1)
                r=rows[config]
                repeats=int(a['repeat_count'])
                count,rem=divmod(int(a['planned_units']),repeats)
                if repeats != len(REPEATS) or rem: raise ValueError('Invalid validation cell')
                for repeat in REPEATS:
                    cmd=['validate','--epoch',epoch,'--feature',r['feature_family'],'--depth',r['train_depth'],'--repeat',str(repeat)]
                    if r['experiment_owner']=='E4': cmd.append('--e4')
                    cells.append((m,config,'MATH_validation',repeat,int(epoch),count,cmd,a['stage_profile']))
            elif stage=='collect' and a['task_kind']=='collect':
                k=a['variant'].removeprefix('k')
                cells.append((m,a['variant'],'MATH_train',None,None,int(a['planned_units']),['collect','--depth',k],a['stage_profile']))
    for m,config,ds,r,epoch,n,cmd,profile in cells:
        for first in range(0,n,25):
            shard=first//25
            key=dict(stage=stage,model_key=m,config_id=config,dataset=ds,repeat=r,epoch=epoch,profile=profile,shard=shard)
            yield key,min(25,n-first),[*cmd,'--model',m,'--shard',str(shard)]


def assign(campaign, sites, stage, model=None, attempt=1):
    frozen = contract()
    safe_id(campaign)
    sites=sorted(safe_id(site) for site in sites)
    if not sites or len(set(sites))!=len(sites) or attempt<1: raise ValueError('Expected unique sites and positive attempt')
    if stage not in ('test','validation','collect') or (model is not None and model not in PAPER_MODELS):raise ValueError('Invalid task scope')
    panel=frozen['panels']['evaluation_sha256' if stage=='test' else 'collection_sha256']
    for i,(key,count,cmd) in enumerate(jobs(stage,model)):
        site=sites[i%len(sites)]
        key.update(campaign=campaign,panel_sha256=panel,protocol=frozen['schema_version'])
        science_id=digest(key)
        assignment_id=digest([science_id,site])
        lease=digest([assignment_id,'lease',attempt])
        yield dict(science_key=key,science_id=science_id,site=site,assignment_id=assignment_id,lease_id=lease,
                   attempt=attempt,attempt_id=digest([lease,'attempt',attempt]),expected_questions=count,serial_latency=False,
                   argv=['python3.11','paper.py',*cmd,'--campaign',campaign])


def stream_commands(rows):
    """Coalesce only a site's own leases with identical non-shard arguments."""
    grouped = {}
    for r in rows:
        argv = r['argv']
        i = argv.index('--shard')
        key = (r['site'], tuple(argv[:i]+argv[i+2:]))
        grouped.setdefault(key, []).append(r)
    for (site, args), group in grouped.items():
        indices = [str(r['science_key']['shard']) for r in group]
        yield dict(site=site, lease_ids=[r['lease_id'] for r in group],
                   expected_questions=sum(r['expected_questions'] for r in group),
                   argv=[*args, '--shards', ','.join(indices)])


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--campaign',required=True)
    p.add_argument('--sites',required=True,help='Comma-separated unique site IDs')
    p.add_argument('--stage',required=True,choices=['test','validation','collect'])
    p.add_argument('--model',choices=sorted(PAPER_MODELS))
    p.add_argument('--attempt',type=int,default=1,help='Increment when issuing fresh leases')
    p.add_argument('--output',type=Path,default=Path('assignments'),help='Root for coordinator manifests')
    a=p.parse_args(argv)
    sites=[s.strip() for s in a.sites.split(',')]
    rows=list(assign(a.campaign,sites,a.stage,a.model,a.attempt))
    by_site={s:[] for s in sorted(sites)}
    for r in rows:by_site[r['site']].append(r)
    folder=a.output/safe_id(a.campaign)/a.stage/(a.model or 'all-models')/f'attempt-{a.attempt:04d}'
    folder.mkdir(parents=True,exist_ok=True)
    with lock(folder/'.write.lock'):
        manifest=dict(schema='paper-site-assignments-v1',campaign=a.campaign,stage=a.stage,model=a.model,attempt=a.attempt,
                      sites=sorted(sites),shards=len(rows),expected_questions=sum(r['expected_questions'] for r in rows),
                      site_sha256={})
        import hashlib
        from runner.paper_store import atomic
        encoded={s:b''.join(canonical(r)+b'\n' for r in group) for s,group in by_site.items()}
        manifest['site_sha256']={s:hashlib.sha256(data).hexdigest() for s,data in encoded.items()}
        streams={s:b''.join(canonical(r)+b'\n' for r in stream_commands(group)) for s,group in by_site.items()}
        manifest['stream_sha256']={s:hashlib.sha256(data).hexdigest() for s,data in streams.items()}
        sealed=folder/'manifest.json'
        if sealed.exists() and json.loads(sealed.read_bytes())!=manifest:
            raise ValueError('Different manifests already sealed for this attempt; issue a new attempt')
        for site,data in encoded.items():
            dest=folder/(site+'.jsonl')
            if dest.exists() and file_hash(dest)!=manifest['site_sha256'][site]:raise ValueError(f'Existing site manifest differs: {dest}')
            if not dest.exists():atomic(dest,data)
        for site,data in streams.items():
            dest=folder/'streams'/(site+'.jsonl')
            if dest.exists() and file_hash(dest)!=manifest['stream_sha256'][site]:
                raise ValueError(f'Existing stream manifest differs: {dest}')
            if not dest.exists():atomic(dest,data)
        once(sealed,manifest)
    print(json.dumps(dict(manifest=str(sealed),shards=manifest['shards'],expected_questions=manifest['expected_questions']),ensure_ascii=False))

if __name__=='__main__':main()

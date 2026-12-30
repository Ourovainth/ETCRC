from runner.paper_grade import GRADER_VERSION
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from runner.paper_cells import run_shard
from runner.paper_transfer import export_bundle,import_bundle


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.tmpdir=Path(self.tmp.name)
        self.src=self.tmpdir/'source'
        self.dest=self.tmpdir/'received'
        self.src.mkdir()
        self.identity=dict(release_digest='freeze',campaign_id='trial')
        self.bundle=self.tmpdir/'bundle'

    def shard(self,idx,ids,repeat=1,seed=2026103005):
        rel=f'E1_main/m/config/test/MATH500/r{repeat:02d}/shards/s{idx:04d}'
        ident=dict(campaign_id='trial',release_digest='freeze',repeat=repeat,engine_seed=seed,model_key='m',config_id='config',dataset='MATH500')
        def generate(qs):
            for q in qs:yield dict(question_id=q['question_id'],calls=[dict(role='main',ids=[1],output_ids=[1])],events=[],visible='x',G_main=1,G_probe=0,G_estimate=0)
        run_shard(self.src/rel,ident,idx,[dict(question_id=q) for q in ids],generate,lambda q,a:dict(q,correct=1))
        return rel

    def test_invalid_repeats_or_seeds_cannot_be_exported(self):
        for r,seed in ((4,2026103008),(3,2026103005)):
            rel=self.shard(0,['a'],repeat=r,seed=seed)
            with self.subTest(repeat=r),self.assertRaisesRegex(ValueError,'repeat'):
                export_bundle(self.src,self.tmpdir/f'bad-{r}',[rel],**self.identity)

    def test_idempotent_conflicts_and_keys(self):
        rel=self.shard(0,['a/1','b'])
        export_bundle(self.src,self.bundle,[rel],**self.identity)
        first=import_bundle(self.bundle,self.dest,**self.identity)
        self.assertGreater(first['added'],0)
        self.assertEqual(import_bundle(self.bundle,self.dest,**self.identity)['added'],0)
        with self.assertRaisesRegex(ValueError,'mismatch'):
            import_bundle(self.bundle,self.dest,release_digest='other',campaign_id='trial')
        other=self.shard(1,['a/1','c'])
        b2=self.tmpdir/'dup-key'
        export_bundle(self.src,b2,[other],**self.identity)
        c=import_bundle(b2,self.dest,**self.identity)
        self.assertEqual(c['status'],'conflict')
        self.assertFalse((self.dest/other).exists())
        self.assertTrue(Path(c['retained']).is_dir())

    def test_conflicting_content_preserved(self):
        path=self.src/'release/evidence.txt';path.parent.mkdir()
        path.write_text('first')
        export_bundle(self.src,self.bundle,['release'],**self.identity)
        import_bundle(self.bundle,self.dest,**self.identity)
        path.write_text('second')
        other=self.tmpdir/'second'
        export_bundle(self.src,other,['release'],**self.identity)
        r=import_bundle(other,self.dest,**self.identity)
        self.assertEqual(r['status'],'conflict')
        self.assertEqual((self.dest/'release/evidence.txt').read_text(),'first')
        self.assertEqual((Path(r['retained'])/'payload/release/evidence.txt').read_text(),'second')

    def test_missing_blob_unsafe_paths_and_damaged_transfer(self):
        base=self.src/'E5_score/m/objects';base.mkdir(parents=True)
        h=hashlib.sha256(b'x').hexdigest()
        (base/'obs.json').write_text(json.dumps({'hidden':{'file':'objects/state.bin','sha256':h}}))
        with self.assertRaisesRegex(ValueError,'missing or changed dependency'):
            export_bundle(self.src,self.bundle,['E5_score'],**self.identity)
        (base/'state.bin').write_bytes(b'x')
        (base/'symlink').symlink_to('/etc/hosts')
        with self.assertRaisesRegex(ValueError,'links'):
            export_bundle(self.src,self.bundle,['E5_score'],**self.identity)
        (base/'symlink').unlink()
        with self.assertRaisesRegex(ValueError,'invalid'):
            export_bundle(self.src,self.bundle,['../source'],**self.identity)
        export_bundle(self.src,self.bundle,['E5_score'],**self.identity)
        (self.bundle/'payload/E5_score/m/objects/state.bin').write_bytes(b'y')
        with self.assertRaisesRegex(ValueError,'checksum'):
            import_bundle(self.bundle,self.dest,**self.identity)
        self.assertFalse((self.dest/'E5_score').exists())

    def test_wrong_repeat_and_missing_grade_block(self):
        rel=self.shard(0,['a'])
        loc=self.src/rel
        other=self.src/rel.replace('r01','r02')
        other.parent.mkdir(parents=True)
        loc.rename(other)
        with self.assertRaisesRegex(ValueError,'assignment'):
            export_bundle(self.src,self.bundle,[str(other.relative_to(self.src))],**self.identity)
        other.rename(loc)
        (loc/'grades.jsonl').unlink()
        with self.assertRaisesRegex(ValueError,'missing'):
            export_bundle(self.src,self.bundle,[rel],**self.identity)

    def test_atomic_failure_and_recovery(self):
        from unittest.mock import patch
        import os
        p=self.src/'release'
        p.mkdir()
        (p/'a').write_text('a')
        (p/'b').write_text('b')
        export_bundle(self.src,self.bundle,['release'],**self.identity)
        link=os.link
        def fail_second(src,dst):
            if Path(dst).name=='b':raise OSError('disk full')
            return link(src,dst)
        with patch('runner.paper_transfer.os.link',side_effect=fail_second):
            with self.assertRaisesRegex(OSError,'disk full'):
                import_bundle(self.bundle,self.dest,**self.identity)
        self.assertFalse((self.dest/'release/a').exists())
        self.assertFalse((self.dest/'.import-journal.json').exists())
        f=self.dest/'release/a'
        f.write_text('a')
        (self.dest/'.import-journal.json').write_text(json.dumps({'new':{'release/a':hashlib.sha256(b'a').hexdigest()}}))
        self.assertEqual(import_bundle(self.bundle,self.dest,**self.identity)['added'],2)

    def test_selected_dependency_closure(self):
        from unittest.mock import patch
        from runner.paper_store import resolve_config,matrix_path,put,digest,file_hash
        # Exercise archived PCA dependencies without scheduling a retired configuration.
        base=resolve_config('qwen3-8b','tree')
        row=dict(base,feature_family='pca32_hidden',
                 controller_dir=base['controller_dir'].replace('full_hidden','pca32_hidden'))
        arch=matrix_path(self.src,row['train_archive'])
        fit=matrix_path(self.src,row['controller_dir'])/'fit'
        ids=['q']
        from runner.etcrc import recipe
        col=dict(**self.identity,utility_length_denominator=40960,grader=GRADER_VERSION,schema='etcrc-paper-v0.2-tree',profile_id='collect_ratio06_b16384',budget=16384,
                 think_ratio=.6,force_think_close=True,model_key=row['model_key'],revision=row['audited_revision'],depth=4,ids=ids,panel_sha256=digest(['panel']))
        put(arch/'manifest.json',col)
        version=digest(col)
        orig=arch/'0000/attempt-1/view.json'
        from paper_test_host import fixture_collection,fixture_natural_prefill
        runtime,_=fixture_collection(self.src,row['model_key'],row['audited_revision'],'trial','freeze')
        pre=fixture_natural_prefill(runtime,1)
        uid=pre['engine_instance']
        folder=orig.parent/'carriers'/'c'
        folder.mkdir(parents=True)
        for member in ('tokens.jsonl','completion.txt'):(folder/member).write_text('')
        producer=dict(host_digest=runtime['_host_digest'],engine_instance=uid,concurrency=1,
                      prefill_sha256=file_hash(Path(runtime['_prefill_dir'])/(uid+'.json')))
        carrier=dict(carrier_id='c',question_id='q',producer=producer,
                     grade=dict(grader_version=GRADER_VERSION,correct=1,status='graded',question_id='q'),directory=str(folder.relative_to(arch)),protocol_version=version)
        put(folder/'outcome.json',carrier)
        put(folder/'receipt.json',dict(sha256=file_hash(folder/'outcome.json'),
            sidecars={n:file_hash(folder/n) for n in ('tokens.jsonl','completion.txt')}))
        put(orig,dict(version=version,carriers={'c':carrier}))
        view=arch/'views/k3/0000.json'
        from runner.paper_collection_proof import producer_digest
        info=dict(version=version,question_id='q',attempt='attempt-1',archive_sha256=file_hash(orig),producers=[producer])
        put(view,dict(archive='0000/attempt-1/view.json',producer_sha256=producer_digest(info),
                      **{k:v for k,v in info.items() if k!='producers'}))
        checks=[file_hash(view)]
        receipt=arch/'0000/result.json'
        put(receipt,dict(**info,views=dict(k3=checks[0])))
        transforms=arch/'transforms/k3'
        transforms.mkdir(parents=True)
        transform=transforms/'pca32.npz';transform.write_bytes(b'shared-pca-fixture')
        put(transforms/'identity.json',dict(source=digest([version,checks,3]),sha256=file_hash(transform)))
        fit.mkdir(parents=True)
        (fit/'prep.npz').write_bytes(b'prep')
        (fit/'e40.pt').write_bytes(b'candidate')
        put(fit/'training.json',dict(view_sha256=checks,producer_sha256=[producer_digest(info)]))
        c=dict(file='e40.pt',sha256=file_hash(fit/'e40.pt'))
        put(fit/'models.json',dict(release_digest='freeze',models=[c],prep_file='prep.npz',prep_sha256=file_hash(fit/'prep.npz'),
            training_sha256=file_hash(fit/'training.json'),version=version,recipe=recipe(),
            inputs=digest([version,checks,[producer_digest(info)],3,'PCA32',5,recipe()]),
            depth=3,family='PCA32',model_key=row['model_key'],revision=row['audited_revision'],shared_pca_sha256=file_hash(transform)))
        seal=self.shard(0,['a'])+'/COMPLETE.json'
        put(fit/'selected.json',dict(checkpoint=c,fit_sha256=file_hash(fit/'models.json'),validation_seals={seal:file_hash(self.src/seal)}))
        entry=str((fit/'selected.json').relative_to(self.src))
        spec=dict(panels=dict(train_ids_sha256=digest(ids),train_rows_sha256=col['panel_sha256']),
                  training=dict(seed=5,controller_method=recipe()['method'],utility_length_denominator=40960))
        with patch('runner.paper_store.contract',return_value=spec),patch(
                'runner.paper_store.csv_rows',return_value=[row]):
            manifest=export_bundle(self.src,self.bundle,[entry],**self.identity)
            for required in [receipt,view,orig,transform,transforms/'identity.json',arch/'manifest.json',fit/'prep.npz',self.src/seal]:
                self.assertIn(str(required.relative_to(self.src)),manifest['objects'])
            self.assertEqual(import_bundle(self.bundle,self.dest,**self.identity)['status'],'accepted')
            intact=view.read_bytes()
            view.write_bytes(b'{}')
            with self.assertRaisesRegex(ValueError,'changed dependency'):
                export_bundle(self.src,self.tmpdir/'corrupt-view',[entry],**self.identity)
            view.write_bytes(intact)
            transform.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'changed dependency'):
                export_bundle(self.src,self.tmpdir/'wrong',[entry],**self.identity)
            transform.unlink()
            with self.assertRaisesRegex(ValueError,'missing or changed dependency'):
                export_bundle(self.src,self.tmpdir/'missing',[entry],**self.identity)

    def test_receiver_can_replay_controller_selection_from_selected_file_only(self):
        from unittest.mock import patch
        from test_paper_tree import FakeEngine,TestGraderFixture
        from paper_test_host import fixture_shard,fixture_collection
        from runner import paper_tree as tree,paper_campaign as campaign
        from runner.paper_store import resolve_config,matrix_path,digest,contract
        row=resolve_config('deepseek-r1-distill-qwen-7b','tree','full_hidden',3,e4=True)
        model=row['model_key'];rev=row['audited_revision']
        archive=matrix_path(self.src,row['train_archive'])
        cd=campaign.controller(self.src,row)
        train=[dict(question_id=str(i),group_id=str(i),partition='train',reference='1',difficulty_level=1) for i in range(2)]
        valid=[dict(question_id='v')]
        frozen=contract()
        frozen['panels'].update(train_ids_sha256=digest(['0','1']),train_rows_sha256=digest(train))
        with patch.object(tree,'NaturalEngine',FakeEngine),patch.object(tree,'Grader',TestGraderFixture),patch.object(campaign,'contract',return_value=frozen),patch(
                'runner.paper_store.contract',return_value=frozen),patch.dict(campaign.PAPER_MODELS[model],hidden_size=40):
            runtime,origin=fixture_collection(self.src,model,rev,'trial','freeze')
            tree.collect(runtime,archive,train,depth=5,model_key=model,**origin,
                profile=dict(hidden_size=40,trigger_ids=[0],close_think_id=2,eos_ids=[3]),
                encode_prompt=lambda t,q:[4] if q['question_id']=='0' else [1])
            fit=tree.fit(archive,cd/'fit',depth=3,family='full_hidden',model_key=model,revision=rev,
                expected_questions=2,**origin)
            for c in fit['models']:
                for rep in (1,2,3):
                    identity=campaign.ident('freeze','trial',row,'validation','MATH_validation',rep,valid,c['sha256'])
                    shard=cd/'validation'/c['name']/f'r{rep:02d}'/'shards/s0000'
                    fixture_shard(self.src,shard,identity,0,valid,
                        lambda qs:iter([dict(question_id='v',visible='1',G_main=1,G_probe=0,G_estimate=0,
                            calls=[dict(role='main',ids=[1])],events=[])]),lambda q,a:dict(question_id='v',correct=1))
            campaign.validate_receipts(self.src,row,valid,'freeze','trial')
            path=str((cd/'fit/selected.json').relative_to(self.src))
            export_bundle(self.src,self.bundle,[path],**self.identity)
            import_bundle(self.bundle,self.dest,**self.identity)
            self.assertEqual(campaign.selected(self.dest,row,'freeze','trial',valid),fit['models'][0])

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

    def shard(self,idx,ids):
        rel=f'E1_main/m/config/test/MATH500/r01/shards/s{idx:04d}'
        ident=dict(campaign_id='trial',release_digest='freeze',repeat=1,model_key='m',config_id='config',dataset='MATH500')
        def generate(qs):
            for q in qs:yield dict(question_id=q['question_id'],calls=[dict(role='main',ids=[1],output_ids=[1])],events=[],visible='x',G_main=1,G_probe=0,G_estimate=0)
        run_shard(self.src/rel,ident,idx,[dict(question_id=q) for q in ids],generate,lambda q,a:dict(q,correct=1))
        return rel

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
        # A selected controller can be sent alone. Its candidate/preprocessor,
        # logs, validation seals and all six shard ledgers are added transitively.
        rel=self.shard(0,['a'])
        fit=self.src/'controllers/m/config/fit'
        fit.mkdir(parents=True)
        def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
        for n in ('prep.npz','training.json','e40.pt'):
            (fit/n).write_bytes(b'{}')
        c=dict(file='e40.pt',sha256=digest(fit/'e40.pt'))
        (fit/'models.json').write_text(json.dumps(dict(models=[c],prep_file='prep.npz',prep_sha256=digest(fit/'prep.npz'),
                                                       training_sha256=digest(fit/'training.json'))))
        seal=rel+'/COMPLETE.json'
        selection=dict(checkpoint=c,validation_seals={seal:digest(self.src/seal)})
        (fit/'selected.json').write_text(json.dumps(selection))
        manifest=export_bundle(self.src,self.bundle,['controllers/m/config/fit/selected.json'],**self.identity)
        self.assertIn(rel+'/grades.jsonl',manifest['objects'])
        self.assertIn('controllers/m/config/fit/prep.npz',manifest['objects'])
        self.assertEqual(import_bundle(self.bundle,self.dest,**self.identity)['status'],'accepted')

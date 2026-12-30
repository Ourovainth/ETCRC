import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from paper_test_host import fixture_shard
from runner.paper_campaign import ident,test_folder as cell_path
from runner.paper_cells import check_seal,run_shard
from runner.paper_fidelity_receipt import ensure_fidelity
from runner.paper_store import digest,file_hash,json_rows,put,read,resolve_config
from runner.paper_transfer import export_bundle,import_bundle


class GradeRecovery(unittest.TestCase):
    def test_only_changed_unbound_and_pending_answers_are_regraded(self):
        qs=[dict(question_id=q,reference='4') for q in ('changed','release','legacy','same','pending')]
        key=dict(release_digest='locked',repeat=1,config_id='toy',model_key='toy')
        calls=[]
        def generate(questions):
            for q in questions:
                yield dict(question_id=q['question_id'],visible='4',termination='EOS',G_main=1,G_probe=0,G_estimate=0,
                           calls=[dict(role='main',ids=[4])],events=[])
        def grade(q,a):
            calls.append(q['question_id'])
            return dict(question_id=q['question_id'],correct=int(a['visible']==q['reference']))
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            def initial(q,a):
                g=grade(q,a)
                if q['question_id']=='pending':g['correct']=None
                return g
            with self.assertRaisesRegex(RuntimeError,'Pending grade'):
                run_shard(root,key,0,qs,generate,initial)
            def cache(q,name):return root/'progress'/digest(q)/(name+'.json')
            a=cache('changed','answer');put(a,dict(read(a),visible='5'))
            g=cache('release','grade');put(g,dict(read(g),grader_release='old',correct=0))
            g=cache('legacy','grade');put(g,{'question_id':'legacy','correct':0})
            calls.clear()
            def unexpected(_):self.fail('cached answer regenerated')
            run_shard(root,key,0,qs,unexpected,grade)
            self.assertEqual(calls,['changed','release','legacy','pending'])
            grades=json_rows(root/'grades.jsonl')
            self.assertEqual([g['correct'] for g in grades],[0,1,1,1,1])
            self.assertTrue(all(g['answer_sha256']==digest(a) and g['grader_release']=='locked'
                                for a,g in zip(json_rows(root/'answers.jsonl'),grades)))


class BaselineDelivery(unittest.TestCase):
    def test_previous_fixture_must_match_the_locked_reference(self):
        from runner.paper_fidelity_receipt import _matches_fixture
        from runner.profiles import ROOT
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            key='release/fidelity/qwen3-4b/Vanilla/record.json'
            prior=dict(model_key='qwen3-4b',method='Vanilla',golden_fixtures=['prior'],environment={'torch':'old'})
            put(root/key,prior)
            inputs={key:file_hash(root/key)}
            lock=dict(source_digest=digest(inputs),inputs=inputs)
            put(root/'release/lock.json',lock)
            scope=dict(four_benchmarks=dict(base_source_digest=digest(inputs),base_fidelity_environment=prior['environment']))
            live=dict(prior,host_digest='host',release_digest=digest(inputs),environment={'torch':'local'})
            current=dict(prior,golden_fixtures=['new'])
            def lookup(p):
                return scope if p==ROOT/'release/paper-scope.json' else read(p)
            with patch('runner.paper_fidelity_receipt.read',side_effect=lookup):
                self.assertTrue(_matches_fixture(root,live,current,digest(inputs)))
                self.assertFalse(_matches_fixture(root,live,current,'unrelated'))
                altered=dict(live,golden_fixtures=['unknown'])
                self.assertFalse(_matches_fixture(root,altered,current,digest(inputs)))
                put(root/'release/lock.json',dict(lock,inputs={}))
                self.assertFalse(_matches_fixture(root,live,current,digest(inputs)))

    def test_live_evidence_copied_verified_and_used_by_reports(self):
        from runner import paper_reports as reports
        row=resolve_config('qwen3-4b','vanilla')
        nonbaseline=resolve_config('qwen3-4b','as')
        qs=[dict(question_id='q',dataset='math')]
        args=dict(release_digest='lock',campaign_id='demo')
        with tempfile.TemporaryDirectory() as t:
            tmp=Path(t);root=tmp/'source';dest=tmp/'dest'
            def shard(row):
                key=ident('lock','demo',row,row['experiment_owner'],'MATH500',1,qs)
                folder=cell_path(root,row,'MATH500',1)/'shards/s0000'
                def gen(items):
                    for q in items:
                        yield dict(q,visible='4',stage=row['experiment_owner'],repeat=1,termination='EOS',
                                   G_main=1,G_probe=0,G_estimate=0,calls=[dict(role='main',ids=[4])],events=[])
                fixture_shard(root,folder,key,0,qs,gen,lambda q,a: dict(q,correct=1))
                return str((folder/'COMPLETE.json').relative_to(root))
            baseline=shard(row);control=shard(nonbaseline)
            bundle=tmp/'bundle'
            m=export_bundle(root,bundle,[baseline,control],**args)
            deps=read(root/baseline)['fidelity_file_sha256']
            self.assertEqual({Path(n).name for n in deps},{'record.json','SHA256SUMS'})
            self.assertTrue(all(m['dependencies'][baseline][k]==h for k,h in deps.items()))
            self.assertFalse(any('/fidelity/' in n for n in m['dependencies'][control]))
            import_bundle(bundle,dest,**args)
            check_seal((dest/baseline).parent)
            record=next(n for n in deps if n.endswith('record.json'))
            checksums=str(Path(record).with_name('SHA256SUMS'))
            original=read(dest/record)
            def report():
                with patch.object(reports,'csv_rows',return_value=[row,nonbaseline]),patch.object(reports,'SIZES',{'MATH500':1}):
                    reports.build(dest,'demo','lock',qs)
                return json_rows(dest/'reports/E1/rounds.jsonl')
            self.assertEqual(len(report()),1)
            self.assertEqual(json_rows(dest/'reports/E1/refs.jsonl')[0]['fidelity_file_sha256'],deps)
            for mutation in [dict(status='failed'),dict(method='DEER'),dict(model_revision='old'),dict(release_digest='other'),
                             dict(golden_fixtures=[]),dict(adapter_sha256={}),dict(environment=dict(original['environment'],python='other'))]:
                with self.subTest(mutation=mutation):
                    put(dest/record,dict(original,**mutation))
                    (dest/checksums).write_text(file_hash(dest/record)+'  record.json\n')
                    with self.assertRaisesRegex(ValueError,'fidelity'):check_seal((dest/baseline).parent)
            (dest/record).unlink()
            self.assertEqual(report(),[])
            self.assertTrue(any('/fidelity/' in r.get('reason','') for r in json_rows(dest/'reports/E1/missing.jsonl')))
            self.assertEqual(len(json_rows(dest/'reports/E2/rounds.jsonl')),1)
            (root/checksums).unlink()
            with self.assertRaises((OSError,ValueError)):export_bundle(root,tmp/'invalid',[baseline],**args)
            # Recompute every transport checksum after lying about the CPU outcome.
            # The receiving coordinator must independently check scientific evidence.
            from runner.paper_transfer import _sums
            forged=tmp/'forged'
            shutil.copytree(bundle,forged)
            payload=forged/'payload'
            put(payload/record,dict(original,status='failed'))
            (payload/checksums).write_text(file_hash(payload/record)+'  record.json\n')
            meta=read(forged/'bundle.json')
            seal=read(payload/baseline)
            for n in (record,checksums):
                h=file_hash(payload/n)
                seal['fidelity_file_sha256'][n]=h
                meta['dependencies'][baseline][n]=h
            put(payload/baseline,seal)
            for n in (record,checksums,baseline):
                meta['objects'][n].update(sha256=file_hash(payload/n),bytes=(payload/n).stat().st_size)
            next(u for u in meta['units'] if u['path']==str(Path(baseline).parent))['seal_sha256']=file_hash(payload/baseline)
            put(forged/'bundle.json',meta)
            (forged/'SHA256SUMS').write_text(_sums(meta,file_hash(forged/'bundle.json')))
            with self.assertRaisesRegex(ValueError,'live fidelity'):import_bundle(forged,tmp/'empty',**args)
            (bundle/'payload'/record).unlink()
            with self.assertRaisesRegex(ValueError,'inventory'):import_bundle(bundle,tmp/'empty',**args)
            self.assertFalse((tmp/'empty'/baseline).exists())

    def test_two_hosts_can_merge_and_resumed_shard_requires_both_producers(self):
        from runner.paper_campaign import test_folder
        row=resolve_config('qwen3-8b','vanilla')
        qs=[dict(question_id=q,dataset='math') for q in ['a','b','c']]
        key=ident('lock','demo',row,'E1','MATH500',1,qs)
        args=dict(release_digest='lock',campaign_id='demo')
        def gen(questions):
            for q in questions:
                yield dict(q,visible='4',stage='E1',repeat=1,termination='EOS',G_main=1,G_probe=0,G_estimate=0,
                           calls=[dict(role='main',ids=[4])],events=[])
        def partial(questions):
            yield from gen(questions[:1])
            raise RuntimeError('shutdown')
        with tempfile.TemporaryDirectory() as tmp:
            tmp=Path(tmp);source=tmp/'workers';dest=tmp/'coord'
            def make(i,panel,generate,host):
                f=test_folder(source,row,'MATH500',1)/'shards'/f's{i:04d}'
                fixture_shard(source,f,key,i,panel,generate,lambda q,a:dict(q,correct=1),host_name=host)
                return f/'COMPLETE.json'
            # A separate completed shard on host A is delivered first. Host B
            # then resumes a different shard that has one durable answer from A.
            first=make(0,qs[:1],gen,'A');bundle=tmp/'bundle0'
            export_bundle(source,bundle,[str(first.relative_to(source))],**args)
            self.assertEqual(import_bundle(bundle,dest,**args)['status'],'accepted')
            with self.assertRaisesRegex(RuntimeError,'shutdown'):make(1,qs[1:],partial,'A')
            second=make(1,qs[1:],gen,'B');bundle=tmp/'bundle1'
            meta=export_bundle(source,bundle,[str(second.relative_to(source))],**args)
            self.assertEqual(import_bundle(bundle,dest,**args)['status'],'accepted')
            seal=check_seal(dest/second.parent.relative_to(source),key)
            self.assertEqual(len(seal['fidelity_file_sha256']),4)
            self.assertEqual({Path(n).parent.name for n in seal['fidelity_file_sha256']},set(seal['host_digests']))
            self.assertTrue(set(seal['fidelity_file_sha256'])<=set(meta['dependencies'][str(second.relative_to(source))]))
            from_a=next(n for n in read(first)['fidelity_file_sha256'] if n.endswith('record.json'))
            (dest/from_a).unlink()
            with self.assertRaises(FileNotFoundError):check_seal(dest/second.parent.relative_to(source),key)

    def test_live_receipt_created_once_and_static_reference_alone_rejected(self):
        from runner.profiles import ROOT
        import sys
        from types import SimpleNamespace
        from unittest.mock import Mock
        model='qwen3-8b';method='Vanilla';rel=Path('release/fidelity')/model/method
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            def generate(rt,m,met,destination):shutil.copytree(ROOT/rel,Path(destination)/m/met)
            host=dict(model=model,release='lock',environment=dict(test=True));h=digest(host)
            put(root/'release/hosts'/h/'environment.json',host)
            rt={'_host_digest':h}
            producer=Mock(side_effect=generate)
            with patch.dict(sys.modules,{'runner.paper_fidelity':SimpleNamespace(report=producer)}):
                rec=ensure_fidelity(root,rt,model,method,'lock')
                self.assertEqual(rec['release_digest'],'lock')
                self.assertEqual(ensure_fidelity(root,rt,model,method,'lock'),rec)
                shutil.copytree(ROOT/rel,root/rel/h,dirs_exist_ok=True)
                with self.assertRaisesRegex(ValueError,'fidelity'):ensure_fidelity(root,rt,model,method,'lock')
                self.assertEqual(producer.call_count,1)

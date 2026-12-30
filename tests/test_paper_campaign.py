from pathlib import Path
import tempfile
import io
import json
from contextlib import redirect_stderr,redirect_stdout
from paper_test_host import fixture_shard
import unittest
from unittest.mock import patch
from runner.paper_campaign import blocks,ident,test_folder as cell_folder,panels,SIZES,options,run,generate_cells
from runner.paper_cells import run_shard,check_seal,validated_grades
from runner.paper_store import (contract,csv_rows,read,digest,release,resolve_config,json_rows,
                               select_candidate,put,put_rows,ROOT,campaign_root)
from runner.profiles import PAPER_MODELS,paper_config

class Paper(unittest.TestCase):
    def test_contract_coverage(self):
        spec=contract();rows=csv_rows('RUN_MATRIX.csv')
        expected=spec['expected']
        self.assertEqual(len(rows),51)
        self.assertEqual(SIZES,{'MATH500':500,'AMC23':40,'AIME24':30,'GPQA_D':198})
        self.assertEqual(tuple(spec['dataset_aliases'].values()),tuple(SIZES))
        self.assertEqual(set(spec['experiment_dirs']),{'E1','E2','E4','E5','E6'})
        self.assertEqual({r['experiment_owner'] for r in rows},{'E1','E2','E4'})
        self.assertEqual({s for r in rows for s in r['used_in'].split('|')},{'E1','E2','E4'})
        self.assertEqual({r['feature_family'] for r in rows if r['controller_dir']},{'full_hidden'})
        for row in rows:
            self.assertNotIn('AIME25',row)
            self.assertEqual({ds:int(row[ds]) for ds in SIZES},SIZES)
            self.assertEqual(int(row['expected_test_answers']),3*sum(SIZES.values()))
        self.assertEqual(expected['official_configs'],len(rows))
        self.assertEqual(expected['official_cells'],len(rows)*len(SIZES)*len(spec['repeats']['ids']))
        self.assertEqual(expected['official_answers'],117504)
        self.assertEqual(sum(int(r['expected_test_answers']) for r in rows),expected['official_answers'])
        self.assertEqual(len({r['config_id'] for r in rows}),len(rows))
        self.assertEqual(sum(r['train_or_direct']=='train_select_freeze' for r in rows),12)
        aux=csv_rows('AUXILIARY_MATRIX.csv')
        self.assertEqual(sum(r['task_kind']=='fit_freeze' for r in aux),expected['controllers'])
        self.assertEqual(sum(int(r['planned_units']) for r in aux if r['task_kind']=='validate'),
                         expected['validation_answers'])
        for key,model in PAPER_MODELS.items():
            rt=dict(revision=model['revision'])
            online=paper_config(rt,key);natural=paper_config(rt,key,'collect_ratio06_b16384')
            self.assertEqual(natural['think_ratio'],.6);self.assertTrue(natural['force_think_close'])
            self.assertEqual(online['think_ratio'],.6);self.assertEqual(len(online['sr18']),18)
        row=resolve_config('qwen3-8b','tree')
        self.assertTrue(row['train_archive'].endswith('/k4'))
        self.assertEqual(cell_folder(Path('/campaign'),row,'AMC23',3),
            Path('/campaign/E1_main/qwen3-8b/Qwen3-8B__ETCRC__full_hidden__k3/test/AMC23/r03'))
        with self.assertRaises(ValueError):resolve_config('qwen3-4b','tree',depth=2)
        self.assertEqual(spec['profiles']['eval_ratio06_b16384']['common_event_close_step_zero_based'],9830)

    def test_model_and_action_scope(self):
        from runner.paper_campaign import main
        actions={'qwen3-4b','qwen3-8b'}
        models={'qwen3-4b','qwen3-8b','qwen3-14b','qwen3-32b','qwq-32b',
                'deepseek-r1-distill-qwen-7b','deepseek-r1-distill-llama-8b'}
        self.assertEqual(set(PAPER_MODELS),models)
        self.assertEqual({r['model_key'] for r in csv_rows('AUXILIARY_MATRIX.csv')},models)
        rows=csv_rows('RUN_MATRIX.csv')
        for stage,panel,methods in [
                ('E1',models,{'Vanilla','NoThinking','TALE-EP','DEER','CGRS','ETCRC'}),
                ('E2',actions,{'Vanilla','AlwaysSuppress','RandomSuppress-0.5','ETCRC'})]:
            self.assertCountEqual([(r['model_key'],r['method']) for r in rows if stage in r['used_in'].split('|')],
                                  [(model,method) for model in panel for method in methods])
        shared=('model_id','audited_revision','online_profile','test_repeat_ids','expected_test_answers',*SIZES)
        for model in actions:
            main_row=resolve_config(model,'tree')
            for method in ('vanilla','tree','as','random'):
                row=resolve_config(model,method)
                with self.subTest(model=model,method=method):
                    self.assertIn('E2',row['used_in'].split('|'))
                    self.assertEqual(row['experiment_owner'],'E2' if method in ('as','random') else 'E1')
                    self.assertEqual([row[k] for k in shared],[main_row[k] for k in shared])
        with patch('runner.paper_campaign.subprocess.Popen') as spawn,redirect_stderr(io.StringIO()):
            for model in models-actions:
                for method in ('as','random'):
                    with self.assertRaises(SystemExit):main([method,'--model',model,'--background'])
            spawn.assert_not_called()

    def test_e4_only_varies_training_depth_and_keeps_main_k3_separate(self):
        from runner.paper_campaign import main
        model='deepseek-r1-distill-qwen-7b'
        baseline=resolve_config(model,'tree')
        self.assertEqual(baseline['experiment_owner'],'E1')
        self.assertTrue(baseline['train_archive'].endswith('/k3'))
        arms=[r for r in csv_rows('RUN_MATRIX.csv') if 'E4' in r['used_in'].split('|')]
        self.assertEqual(arms,[resolve_config(model,'tree',depth=k,e4=True) for k in range(1,6)])
        metadata={'config_id','experiment_owner','used_in','train_depth','output_dir','cell_path',
                  'controller_dir','train_archive'}
        for k,r in enumerate(arms,1):
            self.assertEqual(r['experiment_owner'],'E4')
            self.assertEqual({f for f in baseline if baseline[f]!=r[f]}-metadata,set())
            self.assertTrue(r['train_archive'].endswith(f'/collection/{model}/k5'))
            self.assertEqual(resolve_config(model,'tree',depth=k),baseline if k==3 else r)
            with redirect_stdout(io.StringIO()) as out:
                main(['plan','--method','tree','--model',model,'--e4','--depth',str(k)])
            self.assertEqual(json.loads(out.getvalue())['configs'][0]['id'],r['config_id'])
        for key in ('config_id','controller_dir','output_dir'):
            self.assertEqual(len({r[key] for r in [baseline,*arms]}),6)
        with patch('runner.paper_campaign.subprocess.Popen') as spawn,redirect_stderr(io.StringIO()):
            for flags in (['--model','qwen3-8b','--depth','4'],['--model','qwen3-8b','--e4'],
                          ['--model',model,'--e4','--feature','cheap'],['--model',model,'--depth','6']):
                with self.assertRaises(SystemExit):main(['tree','--background',*flags])
            spawn.assert_not_called()

    def test_retired_jobs_fail_before_starting_a_worker(self):
        from runner.paper_campaign import main
        with patch('runner.paper_campaign.subprocess.Popen') as spawn, redirect_stderr(io.StringIO()):
            for feature in ('cheap','pca32_hidden','pca32_hidden_plus_cheap'):
                with self.assertRaises(ValueError):
                    resolve_config('qwen3-8b','tree',feature)
                with self.assertRaises(SystemExit):
                    main(['tree','--model','qwen3-8b','--feature',feature,'--background'])
            with self.assertRaises(SystemExit):
                main(['vanilla','--model','qwen3-8b','--dataset','AIME25','--background'])
            spawn.assert_not_called()

    def test_repeat_schedule_cli_and_receipt_count(self):
        parser=options()
        with redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
            parser.parse_args(['vanilla','--repeat','4'])
        self.assertEqual(parser.parse_args(['tree','--depth','4']).depth,4)
        with tempfile.TemporaryDirectory() as tmp:
            root=campaign_root(tmp,'example')
            active=resolve_config('qwen3-8b','vanilla')
            for r in (1,2,3,4):
                put(cell_folder(root,active,'AMC23',r)/'shards/s0000/COMPLETE.json',{})
            put(root/'E2_actions/qwen3-8b/Qwen3-8B__AlwaysSuppress/test/AMC23/r01/shards/s0000/COMPLETE.json',{})
            put(root/'E2_actions/qwen3-14b/Qwen3-14B__AlwaysSuppress/test/AMC23/r01/shards/s0000/COMPLETE.json',{})
            put(cell_folder(root,active,'AIME25',1)/'shards/s0000/COMPLETE.json',{})
            put(root/'E3_features/qwen3-8b/Qwen3-8B__ETCRC__cheap__k3/test/AMC23/r01/shards/s0000/COMPLETE.json',{})
            put(root/'controllers/qwen3-8b/Qwen3-8B__ETCRC__cheap__k3/fit/selected.json',{})
            put(root/'controllers/deepseek-r1-distill-qwen-14b/retired/fit/selected.json',{})
            for cmd in ('plan','status'):
                info=run(parser.parse_args([cmd,'--workspace',tmp,'--campaign','example']))
                self.assertEqual(info['complete_test_shards'],4)
                if cmd=='status':self.assertEqual(info['selected'],0)
                self.assertEqual(info['repeat_ids'],[1,2,3])
                self.assertEqual(info['engine_seeds'],[2026103005,2026103006,2026103007])

    def test_default_scheduler_passes_matching_seeds_without_serial_e1(self):
        a=options().parse_args(['vanilla','--model','qwen3-8b','--dataset','MATH500'])
        row=resolve_config(a.model,'vanilla')
        receipts=[]
        def stream(path,key,groups,generate,grader,execution,on_seal):
            list(generate([q for _,qs in groups for q in qs],None))
            receipts.append((key['repeat'],key['engine_seed'],execution['seed']))
        with tempfile.TemporaryDirectory() as tmp,patch('runner.paper_online.Online') as online, \
             patch('runner.paper_latency.prepare') as prepare, \
             patch('runner.paper_latency.timed_answers',return_value=[]) as timed, \
             patch('runner.paper_grade.Grader'),patch('runner.paper_campaign.run_stream',stream),redirect_stdout(io.StringIO()):
            generate_cells(a,Path(tmp),row,'lock',dict(gpu='0',_host_digest='h'),[],
                           [dict(question_id='test',dataset='math')])
        seeds=[2026103005,2026103006,2026103007]
        self.assertEqual(receipts,[(r,v,v) for r,v in enumerate(seeds,1)])
        self.assertEqual([c.kwargs['seed'] for c in online.call_args_list],seeds)
        self.assertEqual([c.kwargs['concurrency'] for c in online.call_args_list],[8,8,8])
        prepare.assert_not_called()
        timed.assert_not_called()

    def test_frozen_references_match_three_round_adapter(self):
        from runner.paper_fidelity_receipt import BASELINES,_reference
        for model in PAPER_MODELS:
            for method in BASELINES:
                record=_reference(Path('release/fidelity')/model/method)
                self.assertEqual(record['matched_overrides']['rounds'],3)

    def test_data_if_installed(self):
        if not (ROOT/'data'/contract()['panels']['collection_file']).exists():self.skipTest('Install panels with setup_paper.sh')
        t,v,e=panels(ROOT/'data',contract());self.assertEqual((len(t),len(v),len(e)),(500,100,768))
        self.assertEqual([len(g) for _,g in blocks(e[:30])],[25,5])
    def test_individual_call_prompts_replay(self):
        from runner.paper_cells import pack_calls,restore_calls
        base=list(range(4000))
        a={'prompt_ids':base,'calls':[{'prompt_ids':base,'ids':[4,5]},
             {'prompt_ids':base+[4,5,100], 'ids':[0,6]}, {'prompt_ids':base+[4,5,101],'ids':[6]}]}
        packed=list(pack_calls(a))
        self.assertLess(sum(len(c['prompt_replay']['suffix']) for c in packed),10)
        self.assertEqual([c['prompt_ids'] for c in restore_calls(a,packed)],[c['prompt_ids'] for c in a['calls']])
        packed[1]['prompt_replay']['suffix'].append(15)
        with self.assertRaises(ValueError):list(restore_calls(a,packed))
    def test_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            a=release(tmp);self.assertEqual(a,release(tmp))
            lock=read(Path(tmp)/'release/lock.json');self.assertIn('paper.py',lock['inputs'])
            self.assertTrue(any(k.endswith('/eval.lock') for k in lock['inputs']))
            self.assertEqual(len([k for k in lock['inputs'] if k.startswith('release/fidelity/')]),70)

    def test_stream_upgrade_only_accepts_exact_deer_releases(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'release/lock.json'
            current=release(tmp)
            stream=read(path)
            def prior(version):
                inputs={'paper.py':version}
                return dict(stream,inputs=inputs,source_digest=digest(inputs))
            base,reduced=prior('base'),prior('reduced')
            scope=dict(base_source_digest=base['source_digest'],
                       reduced_source_digest=reduced['source_digest'],stream_source_digest=current)
            def lookup(p):
                return scope if p==ROOT/'release/paper-scope.json' else read(p)
            with patch('runner.paper_store.read',side_effect=lookup):
                for original in (reduced,base):
                    put(path,original)
                    self.assertEqual(release(tmp),original['source_digest'])
                    self.assertEqual(read(path),original)
                    self.assertEqual(read(path.with_name('stream.json')),stream)
                put(path.with_name('scope.json'),reduced)
                self.assertEqual(release(tmp),base['source_digest'])
                self.assertEqual(read(path.with_name('scope.json')),reduced)
                put(path.with_name('scope.json'),prior('unknown'))
                with self.assertRaises(ValueError):release(tmp)
                put(path.with_name('scope.json'),reduced)
                scope['stream_source_digest']='other'
                with self.assertRaises(ValueError):release(tmp)
                scope['stream_source_digest']=current
                for invalid in (prior('unknown'),dict(base,inputs={'paper.py':'changed'})):
                    put(path,invalid)
                    with self.assertRaises(ValueError):release(tmp)

    def test_panel_reduction_requires_exact_releases_and_preserves_old_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            current=release(tmp)
            path=Path(tmp)/'release/lock.json'
            new=read(path)
            inputs={'paper.py':'prior'}
            prior=dict(new,inputs=inputs,source_digest=digest(inputs))
            scope=read(ROOT/'release/paper-scope.json')
            four=scope['four_benchmarks']
            four.update(source_digest=current,base_source_digest=prior['source_digest'])
            def lookup(p):
                return scope if p==ROOT/'release/paper-scope.json' else read(p)
            with patch('runner.paper_store.read',side_effect=lookup):
                put(path,prior)
                for _ in range(2):
                    self.assertEqual(release(tmp),prior['source_digest'])
                    self.assertEqual(read(path),prior)
                    self.assertEqual(read(path.with_name('four-benchmarks.json')),new)
                four['source_digest']='unapproved'
                with self.assertRaises(ValueError):release(tmp)
                four['source_digest']=current
                for invalid in (dict(prior,inputs={}),dict(prior,source_digest='unknown'),
                                dict(prior,protocol_version='other')):
                    put(path,invalid)
                    with self.assertRaises(ValueError):release(tmp)

    def test_validation_utility_can_choose_any_epoch(self):
        cs=[dict(epoch=e) for e in (40,160,600)]
        scores={c['epoch']:[dict(question_id='q',repeat=r,correct=0,total_tokens=1)
                            for r in (1,2,3)] for c in cs}
        self.assertEqual(select_candidate(cs,scores,['q'])['selected_epoch'],40)
        # One additional correct answer outweighs the 30k extra tokens at 1/40960.
        for r in scores[160]:r['total_tokens']+=10000
        scores[160][0]['correct']=1
        best=select_candidate(cs,scores,['q'])
        self.assertEqual(best['selected_epoch'],160)
        self.assertEqual(best['candidate_scores'][1]['integer_utility'],40960-30003)
        scores[600][0]['correct']=1
        self.assertEqual(select_candidate(cs,scores,['q'])['selected_epoch'],600)

    def test_no_accuracy_gate_tie_break(self):
        cs=[dict(epoch=e) for e in (600,160,40)]
        scores={c['epoch']:[dict(question_id='q',repeat=r,correct=0,total_tokens=500+(c['epoch']==600))
                             for r in (1,2,3)] for c in cs}
        self.assertEqual(select_candidate(cs,scores,['q'])['selected_epoch'],40)
        scores[600].append(dict(scores[600][0],repeat=4))
        with self.assertRaises(ValueError):select_candidate(cs,scores,['q'])
        del scores[600][-2:]
        with self.assertRaises(ValueError):select_candidate(cs,scores,['q'])
    def test_resume_and_raw_link(self):
        row=resolve_config('qwen3-8b','deer');qs=[{'question_id':'q/1'},{'question_id':'q/2'}]
        key=ident('lock','camp',row,'E1','MATH500',1,qs);calls=[]
        def gen(qs):
            for q in qs:
                calls.append(q['question_id'])
                yield dict(q,G_main=2,G_estimate=0,G_probe=1,termination='EOS',visible='4',events=[],calls=[
                    dict(role='main',ids=[0,3]),dict(role='probe',ids=[4])])
        def grade(q,a):return dict(q,correct=int(q==qs[0]))
        with tempfile.TemporaryDirectory() as tmp:
            cell=Path(tmp);shard=cell/'shards/s0000'
            def interrupt(qs):yield from gen(qs[:1]);raise RuntimeError('disconnect')
            with self.assertRaises(RuntimeError):fixture_shard(cell,shard,key,0,qs,interrupt,grade)
            with self.assertRaisesRegex(RuntimeError,'Pending grade'):
                fixture_shard(cell,shard,key,0,qs,gen,lambda q,a:dict(q,correct=None))
            self.assertFalse((shard/'COMPLETE.json').exists())
            fixture_shard(cell,shard,key,0,qs,gen,grade)
            fixture_shard(cell,shard,key,0,qs,gen,grade)
            self.assertEqual(calls,['q/1','q/2'])
            rows=validated_grades(cell,qs,key);self.assertEqual([r['total_tokens'] for r in rows],[3,3])
            with self.assertRaises(ValueError):fixture_shard(cell,shard,dict(key,repeat=2),0,qs,gen,grade)
            put_rows(shard/'answers.jsonl',[])
            with self.assertRaisesRegex(ValueError,'checksum'):check_seal(shard)

    def test_reject_abbreviated_background_before_spawning(self):
        from runner.paper_campaign import main
        with tempfile.TemporaryDirectory() as tmp, patch('runner.paper_campaign.subprocess.Popen') as spawn:
            args=['vanilla','--model','qwen3-8b','--workspace',tmp]
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                main(args+['--back'])
            spawn.assert_not_called()
            spawn.return_value.pid=10
            with redirect_stdout(io.StringIO()):
                main(args+['--background'])
            self.assertEqual(spawn.call_args.args[0][2:],args)

    def test_deferred_grade_allows_other_shards_to_finish_but_never_publishes_success(self):
        from runner.paper_review import PendingGrades
        args=options().parse_args(['as','--model','qwen3-4b','--dataset','MATH500'])
        qs=[dict(question_id=str(i),dataset='math') for i in range(26)]
        rt={'gpu':'0','_host_digest':'test'}
        row=resolve_config(args.model,'as')
        with tempfile.TemporaryDirectory() as tmp, patch('runner.paper_campaign.run_stream',
                side_effect=[PendingGrades('q1'),None,None]) as visit, \
                redirect_stderr(io.StringIO()),redirect_stdout(io.StringIO()),self.assertRaises(PendingGrades):
            generate_cells(args,Path(tmp),row,'release',rt,[],qs)
        self.assertEqual(visit.call_count,3)
        for call in visit.call_args_list:
            self.assertEqual([len(g) for _,g in call.args[2]],[25,1])

    def test_misrouted_answer_is_rejected_before_caching(self):
        row=resolve_config('qwen3-4b','as')
        qs=[dict(question_id='q',dataset='amc',reference='17')]
        identity=ident('lock','trial',row,'E2','AMC23',1,qs)
        for mismatch in (dict(method='Vanilla'),dict(dataset='math'),dict(stage='E1'),dict(repeat=2)):
            with self.subTest(mismatch=mismatch), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp)
                def generate(qs):
                    yield dict(question_id='q',visible='17',calls=[dict(role='main',ids=[1])],
                               events=[],G_main=1,G_probe=0,G_estimate=0,**mismatch)
                with self.assertRaisesRegex(ValueError,'Wrong method'):
                    fixture_shard(root,root/'cell/shards/s0000',identity,0,qs,generate,
                                  lambda q,a:dict(question_id='q',correct=1))
                self.assertFalse(list(root.rglob('answer.json')))

    def test_sealed_validation_and_report_are_bound_to_reference_and_question(self):
        from runner.paper_reports import read_round
        qs=[dict(question_id='q',dataset='math',question='2+4?',reference='6')]
        for stage,ds,method in [('validation','MATH_validation','tree'),('E2','MATH500','as')]:
            with self.subTest(stage=stage),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp)
                row=resolve_config('qwen3-4b',method)
                key=ident('lock','test',row,stage,ds,1,qs,'frozen' if stage=='validation' else None)
                cell=root/'cell'
                def generate(qs):
                    yield dict(question_id='q',visible='6',termination='EOS',events=[],G_main=1,
                               G_probe=0,G_estimate=0,calls=[dict(role='main',ids=[1])])
                fixture_shard(root,cell/'shards/s0000',key,0,qs,generate,lambda q,a:dict(question_id='q',correct=1))
                for altered in ([dict(qs[0],reference='7')],[dict(qs[0],question='2+5?')]):
                    with self.assertRaisesRegex(ValueError,'reference'):
                        if stage=='validation':
                            validated_grades(cell,altered,key)
                        else:
                            read_round(cell,key,altered,root)

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from runner import paper_reports as reports
from runner.paper_campaign import ident,test_folder as folder
from runner.paper_cells import run_shard
from runner.paper_store import csv_rows,json_rows

class ReportTests(unittest.TestCase):
    def test_four_rounds_five_datasets_shared_refs(self):
        sizes={'MATH500':2,'AMC23':1,'AIME24':1,'AIME25':1,'GPQA_D':1}
        alias=dict(zip(('math','amc','aime','aime25','gpqa'),sizes))
        panel=[dict(dataset=d,question_id=f'{d}/{i}') for d,k in alias.items() for i in range(sizes[k])]
        vanilla=next(r for r in csv_rows('RUN_MATRIX.csv') if r['model_key']=='qwen3-8b' and r['method']=='Vanilla')
        suppress=next(r for r in csv_rows('RUN_MATRIX.csv') if r['model_key']=='qwen3-8b' and r['method']=='AlwaysSuppress')
        with tempfile.TemporaryDirectory() as t, patch.object(reports,'SIZES',sizes),patch.object(reports,'csv_rows',return_value=[vanilla,suppress]):
            root=Path(t)
            for row in (vanilla,suppress):
                own=row['experiment_owner']
                for d,ds in alias.items():
                    qs=[q for q in panel if q['dataset']==d]
                    for rep in range(1,5):
                        key=ident('lock','campaign',row,own,ds,rep,qs)
                        def generate(chosen):
                            for q in chosen:
                                l=10 if d=='math' else 2
                                n=l if row==vanilla else 1
                                yield dict(question_id=q['question_id'],termination='EOS',stage=own,repeat=rep,
                                           visible='OK',G_main=n,G_probe=0,G_estimate=0,
                                           calls=[dict(role='main',ids=[1]*n,output_ids=[1]*n)],events=[dict(kind='sr18',requested_action='S',
                                           actual_action='S' if row==suppress else 'A')])
                        run_shard(folder(root,row,ds,rep)/'shards/s0000',key,0,qs,generate,
                                  lambda q,a:dict(question_id=q['question_id'],correct=int(d=='math')))
            out=reports.build(root,'campaign','lock',panel)
            e1=json_rows(root/'reports/E1/macro.jsonl')[0]
            self.assertEqual(e1['accuracy_pct'],20)
            self.assertAlmostEqual(e1['total_tokens_per_question'],3.6)
            self.assertEqual(out['unique_answers_in_complete_rounds'],48)
            e2=json_rows(root/'reports/E2/macro.jsonl')[1]
            self.assertEqual(e2['vanilla_tokens_saved_pct'],58)
            self.assertEqual(e2['suppression_rate'],1)
            e1refs=json_rows(root/'reports/E1/refs.jsonl')
            e2refs=json_rows(root/'reports/E2/refs.jsonl')
            self.assertEqual(e1refs,[r for r in e2refs if r['generation_owner']=='E1'])
            (folder(root,suppress,'AIME24',1)/'shards/s0000/COMPLETE.json').unlink()
            out=reports.build(root,'campaign','lock',panel)
            self.assertEqual(out['stages']['E2']['macro_cells'],1)
            self.assertEqual(out['stages']['E2']['dataset_cells'],9)
            self.assertTrue(json_rows(root/'reports/E2/missing.jsonl'))

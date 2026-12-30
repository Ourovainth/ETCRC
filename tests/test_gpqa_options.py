import csv
import json
from collections import Counter
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from runner.paper_gpqa import LETTERS,LEGACY_SHA,materialize,norm,rebuild,sha,split_prompt
from runner.paper_store import contract,file_hash,ROOT,PAPER_DIR

class FrozenOptions(unittest.TestCase):
    def setUp(self):
        self.panels=contract()['panels']; self.rev=self.panels['gpqa_options_revision']
        self.manifest=json.loads((PAPER_DIR/self.rev['manifest']).read_bytes())
    def test_frozen_counts_and_exceptions(self):
        rows=self.manifest['rows']; self.assertEqual(len(rows),198)
        self.assertEqual(Counter(r['new_reference'] for r in rows.values()),dict(A=50,B=50,C=49,D=49))
        self.assertEqual(len({r['official_id'] for r in rows.values()}),198)
        with (PAPER_DIR/self.rev['strata_file']).open(encoding='utf-8-sig') as f:
            timed=[rows[r['question_id']]['new_reference'] for r in csv.DictReader(f) if r['dataset']=='GPQA_D']
        self.assertEqual(Counter(timed),dict(A=3,B=3,C=2,D=2))
        self.assertEqual([k for k,r in rows.items() if LETTERS[r['old_correct_index']]!=r['legacy_reference']],['GPQA-D:DEER:143'])
        self.assertEqual(rows['GPQA-D:DEER:168']['new_option_order'][3],3)
        self.assertNotEqual(norm('L^2'),norm('l^2'))
    def test_real_roundtrip_and_tampering(self):
        src=ROOT/'data'/self.rev['legacy_evaluation_file']
        if not src.is_file():self.skipTest('Install paper panel to run full-source check')
        raw=src.read_bytes();new=rebuild(raw,self.manifest)
        oldq=list(map(json.loads,raw.splitlines()));newq=list(map(json.loads,new.splitlines()))
        self.assertEqual(len(newq),768);self.assertEqual([x['question_id'] for x in oldq],[x['question_id'] for x in newq])
        for a,b,lo,ln in zip(oldq,newq,raw.splitlines(keepends=True),new.splitlines(keepends=True),strict=True):
            if a['dataset']!='gpqa':
                self.assertEqual(lo,ln);continue
            stem,options=split_prompt(a['question']);stem2,permuted=split_prompt(b['question'])
            self.assertEqual(stem,stem2);self.assertCountEqual(options,permuted)
            self.assertEqual(sha(norm(permuted[LETTERS.index(b['reference'])])),self.manifest['rows'][a['question_id']]['correct_text_sha256'])
        with tempfile.TemporaryDirectory() as tmp:
            old=Path(tmp)/src.name;old.write_bytes(raw)
            out=materialize(tmp,PAPER_DIR,self.panels);self.assertEqual(file_hash(old),LEGACY_SHA)
            self.assertEqual(out,materialize(tmp,PAPER_DIR,self.panels,check=True))
            out.write_bytes(b'other')
            with self.assertRaises(ValueError):materialize(tmp,PAPER_DIR,self.panels)
            self.assertEqual(out.read_bytes(),b'other')
        # An older installation needs no downloads or writes to evaluate the retained rows.
        from runner.paper_gpqa import evaluation_rows
        with tempfile.TemporaryDirectory() as tmp:
            spec=contract()
            previous=Path(tmp)/'evaluation.jsonl'
            installed=Path(tmp)/'evaluation.gpqa-options-v2.jsonl'
            extra=b'{"dataset":"aime25","question_id":"retired"}\n'
            previous.write_bytes(raw+extra)
            installed.write_bytes(new+extra)
            self.assertEqual(evaluation_rows(tmp,PAPER_DIR,spec),newq)
            self.assertEqual(set(Path(tmp).iterdir()),{previous,installed})
            self.assertEqual(previous.read_bytes(),raw+extra)
            self.assertEqual(installed.read_bytes(),new+extra)
            installed.write_bytes(extra+new.split(b'\n',1)[1])
            with self.assertRaises(ValueError):evaluation_rows(tmp,PAPER_DIR,spec)
        m=deepcopy(self.manifest); row=next(iter(m['rows'].values()))
        row['new_reference']=LETTERS[(LETTERS.index(row['new_reference'])+1)%4]
        with self.assertRaises(ValueError):rebuild(raw,m)

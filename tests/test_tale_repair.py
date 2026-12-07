import tempfile
import unittest
from pathlib import Path

from runner import tale_repair as repair
from runner.cli import ROOT, load, panel, write


class RepairPanelTest(unittest.TestCase):
    def test_selection_merge_and_wrong_source_rejection(self):
        rows = panel('TALE', ROOT/'data')
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            rt = dict(data_dir=str(ROOT/'data'), output_dir=tmp,
                      revision='2069b3fae1114555f3c020c81410e51fa0f656f2')
            old = base/'TALE'
            old.mkdir()
            settings = load(ROOT/'configs/prompt_baselines.json')['TALE']
            del settings['budget_parser']
            write(old/'manifest.json', dict(prompt_baseline=settings, protocol=load(ROOT/'configs/protocol.json'),
                                            model_revision=rt['revision'], panel_sha=load(ROOT/'configs/panels.json')))
            remaining = repair.EXPECTED.copy()
            correct = repair.OLD_CORRECT.copy()
            ds = base/'repair'
            for i,q in enumerate(rows):
                group = q['dataset']
                bad = remaining[group] > 0
                remaining[group] -= int(bad)
                score = int(not bad and correct[group] > 0)
                correct[group] -= score
                directory = old/f'{i:04}'
                directory.mkdir()
                record = dict(method='TALE', qid=q['question_id'], termination='INVALID_BUDGET' if bad else 'EOS',
                              G_main=0 if bad else 5, G_probe=0, G_estimate=1, estimated_budget=None if bad else 12,
                              attempt='attempt-1')
                write(directory/'result.json', record)
                write(directory/'grade.json', dict(record, correct=score))
                if bad:
                    (directory/'attempt-1').mkdir()
                    write(directory/'attempt-1/requests.json', [dict(stage='estimate', ids=[1])])
                    dest = ds/'TALE'/directory.name
                    dest.mkdir(parents=True)
                    record.update(G_main=3, termination='EOS', estimated_budget=-1)
                    write(dest/'result.json', record)
                    write(dest/'grade.json', dict(record, correct=1))
            plan = repair.prepare(rt)
            self.assertEqual(len(plan['targets']), 80)
            totals = repair.summarize(rt, plan, ds)['overall']
            self.assertEqual((totals['questions'], totals['confirmed_correct'], totals['repaired']), (798, 683, 80))
            self.assertEqual(totals['mean_total_tokens'], (718*6+80*4)/798)
            key = next(iter(plan['targets']))
            (old/key/'attempt-1/requests.json').write_text('[]')
            with self.assertRaisesRegex(ValueError,'estimate evidence'):
                repair.prepare(rt)

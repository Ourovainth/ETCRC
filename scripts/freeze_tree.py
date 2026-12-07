from pathlib import Path
from runner.profiles import protocol
import sys
from runner.cli import ROOT,load,panel,write
from runner.policy import select_checkpoints


def freeze(rt):
    tc=protocol(rt)['training']
    out=ROOT/rt['output_dir'];training=out/'training'
    models=load(training/'models.json')['models'];rows=[]
    questions=[q for q in panel('collect',ROOT/rt['data_dir']) if q['partition']=='validation']
    for i,q in enumerate(questions):
        for m in models:
            v,g=[load(out/'validation'/k/f'{i:04}'/'grade.json') for k in ('Vanilla',m['name'])]
            if v['qid']!=g['qid'] or g['qid']!=q['question_id'] or None in (v['correct'],g['correct']):
                raise ValueError('Validation requires reviewed, aligned grades')
            rows.append(dict(group_id=q['group_id'],policy=m['name'],accuracy=g['correct'],total_tokens=g['G_main'],
                accuracy_change_vs_Vanilla=g['correct']-v['correct'],tokens_saved_vs_Vanilla=v['G_main']-g['G_main']))
    chosen,diagnostics=select_checkpoints(models,rows,tc['validation_epsilon'])
    write(training/'validation.json',diagnostics)
    primary,=[m for m in chosen if m['seed']==tc['primary_seed']]
    write(training/'selected.json',primary)


if __name__=='__main__':freeze(load(Path(sys.argv[1])))

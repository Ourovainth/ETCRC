"""Score already generated outputs in a separate DEER scoring environment."""
import argparse
import json
import os
from pathlib import Path
import re
import sys
from runner.cli import ROOT,load,panel,write

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--runtime',type=Path,required=True)
    p.add_argument('--method',choices=['VanillaRatio06','DEER','CGRS','FullHiddenLinearTree','TALE','NoThinking'],required=True)
    p.add_argument('--self-test',action='store_true')
    args=p.parse_args()
    scorer=Path(os.environ.get('ETCRC_SCORER',ROOT/'.scorer'))
    sys.path[:0]=[str(scorer/'antlr47'),str(scorer/'deps'),str(ROOT/'vendor/deer_score')]
    import latex2sympy2
    sys.path.pop(0)
    for name in list(sys.modules):
        if name=='antlr4' or name.startswith('antlr4.'):sys.modules.pop(name)
    from utils.grader import check_is_correct
    from utils.parser import extract_answer,parse_ground_truth,strip_string
    if args.self_test:
        from sympy.parsing.latex import parse_latex
        assert str(parse_latex(r'\frac{1}{2}'))=='1/2'
        assert str(latex2sympy2.latex2sympy(r'\frac{1}{2}'))=='1/2'
        assert check_is_correct(extract_answer(r'\boxed{4}','math'),'4')
        print('DEER scorer OK')
        return
    unsafe=re.compile(r"__|[\x00;'\"\x60]|\b(import|eval|exec|open|lambda|globals|locals|getattr|setattr|builtins|subprocess|os|sys)\b")
    rt=load(args.runtime);out=ROOT/rt['output_dir']/args.method
    rows=panel(args.method,ROOT/rt['data_dir'])
    if os.environ.get('ETCRC_VALIDATION')=='1':
        out=out.parent/'validation'/os.environ['ETCRC_VARIANT']
        rows=[dict(q,dataset='math') for q in panel('collect',ROOT/rt['data_dir']) if q['partition']=='validation']
    for f in sorted(out.glob('[0-9]*/result.json')):
        q=rows[int(f.parent.name)];r=load(f)
        assert q['question_id']==r['qid']
        pred=extract_answer(r['visible'],q['dataset'])
        gold=parse_ground_truth({'answer':q['reference']},q['dataset'])[1]
        review=any(unsafe.search(x) or unsafe.search(strip_string(x)) for x in (pred,gold))
        score=0 if r['termination']=='METHOD_CONFIDENCE_FAILURE' else None if review else int(check_is_correct(pred,gold))
        write(f.parent/'grade.json',dict(qid=r['qid'],correct=score,pred=pred,gold=gold,
              termination=r['termination'],G_main=r['G_main'],G_probe=r['G_probe'], **({'estimated_budget':r['estimated_budget'], 'G_estimate':r['G_estimate'], 'forced_close':r['forced_close']} if args.method=='TALE' else {})))
if __name__=='__main__':main()

#!/usr/bin/env python3
"""Public experiment entry point. Pick the evaluation environment before importing CUDA."""
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
if __name__=='__main__':
    from argparse import ArgumentParser
    os.environ['PYTHONPATH']=os.pathsep.join([str(ROOT/'src'),str(ROOT/'vendor'),os.environ.get('PYTHONPATH','')])
    sys.path[:0]=[str(ROOT/'src'),str(ROOT/'vendor')]
    cpu={'plan','status','export','import','review'}  # report/select verify CPU torch checkpoint contents in eval env
    env=os.getenv('ETCRC_EVAL_PY',str(ROOT/'.venv-eval/bin/python'))
    if (len(sys.argv)>1 and sys.argv[1] not in cpu and not any(s in sys.argv for s in ('--help','-h'))
        and Path(env).is_file() and not os.getenv('ETCRC_PAPER_EXEC')):
        os.environ['ETCRC_PAPER_EXEC']='1'
        os.execv(env,[env,__file__,*sys.argv[1:]])
    from runner.paper_campaign import main
    main()

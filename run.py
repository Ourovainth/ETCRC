"""One command per method. Use the isolated environment for each stage."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from contextlib import ExitStack

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
from runner.cli import load, panel, write

from runner.profiles import MODELS, resolve_runtime, runtime_path
from runner.supervision import acquire, detach, status

METHODS={'tree':('FullHiddenLinearTree','run_tree'),'vanilla':('VanillaRatio06','run_vanilla'),
         'deer':('DEER','run_deer'),'cgrs':('CGRS','run_cgrs'),
         'nothinking':('NoThinking','run_nothinking'),'tale':('TALE','run_tale')}


def stage(env,script,*args,extra=None):
    exe=ROOT/f'.venv-{env}/bin/python'
    if not exe.exists():raise SystemExit('请先运行 bash setup.sh')
    settings=dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,[ROOT/'src',ROOT/'vendor'])))
    for k in ['ETCRC_VALIDATION','ETCRC_VARIANT','ETCRC_CHECKPOINT']:settings.pop(k,None)
    settings.update(extra or {})
    state=Path(settings['ETCRC_STATUS_DIR'])
    for attempt in range(1,4):
        status(state,'running',stage=script,variant=settings.get('ETCRC_VARIANT'),gpu=settings.get('ETCRC_RUN_GPU'),attempt=attempt)
        proc=subprocess.run([exe,ROOT/'scripts'/script,*args],cwd=ROOT,env=settings)
        if proc.returncode==0:return
        if proc.returncode not in (-9,75) or attempt==3:
            raise subprocess.CalledProcessError(proc.returncode,proc.args)
        delay=60*attempt
        print(f'{script} transient exit {proc.returncode}; retry in {delay}s',flush=True)
        status(state,'retry_wait',stage=script,attempt=attempt,delay=delay)
        time.sleep(delay)


def evaluate(name,runtime,extra=None):
    method,script=METHODS[name]
    stage('eval',script+'.py','--runtime',runtime,extra=extra)
    stage('grade','grade_results.py','--method',method,'--runtime',runtime,extra=extra)


def build_summary(method,rt):
    out=ROOT/rt['output_dir']/method;groups={}
    for i,q in enumerate(panel(method,ROOT/rt['data_dir'])):
        g=load(out/f'{i:04}'/'grade.json')
        if g['qid']!=q['question_id']:raise ValueError('Mismatched grade')
        groups.setdefault(q['dataset'],[]).append(g)
    report={}
    for ds,rows in groups.items():
        n=len(rows);graded=[r for r in rows if r['correct'] is not None]
        report[ds]=dict(questions=n,graded=len(graded),pending_review=n-len(graded),
            accuracy=sum(r['correct'] for r in graded)/n if n==len(graded) else None,
            mean_main_tokens=sum(r['G_main'] for r in rows)/n,
            mean_total_tokens=sum(r['G_main']+r['G_probe']+r.get('G_estimate',0) for r in rows)/n)
        if method == 'TALE':
            report[ds]['mean_estimate_tokens'] = sum(r['G_estimate'] for r in rows)/n
            report[ds]['unmatched_estimates'] = sum(r['estimated_budget'] == -1 for r in rows)
            report[ds]['zero_estimates'] = sum(r['estimated_budget'] == 0 for r in rows)
            report[ds]['forced_closures'] = sum(r['forced_close'] for r in rows)
    return report


def summary(method,rt):
    report=build_summary(method,rt)
    out=ROOT/rt['output_dir']/method
    write(out/'summary.json',report)
    print(json.dumps(report,indent=2))


def main():
    p=argparse.ArgumentParser();p.add_argument('method',choices=METHODS)
    p.add_argument('--background',action='store_true',help='断开 SSH 后继续，日志写入输出目录')
    p.add_argument('--check',action='store_true',help='仅检查冻结面板并显示流程')
    p.add_argument('--gpu', type=int, metavar='N', help='本次运行使用的 GPU 编号，覆盖 runtime 中的默认值')
    p.add_argument('--model',choices=MODELS,help='固定模型版本并隔离输出目录')
    p.add_argument('--runtime',type=Path)
    args=p.parse_args()
    name=args.method
    default_runtime=runtime_path(args.model) if args.model else ROOT/'configs/runtime.local.json'
    runtime=(args.runtime or default_runtime).resolve()
    if args.model=='qwen3-8b' and not args.runtime and not runtime.exists():
        runtime=ROOT/'configs/runtime.local.json'
    if args.gpu is not None and args.gpu < 0:
        p.error('--gpu 需要非负整数')
    if args.check and args.runtime is None and not runtime.exists():runtime=ROOT/'configs/runtime.example.json'
    if not runtime.is_file():raise SystemExit(f'未找到 {runtime}，请先为所选模型运行 setup.sh')
    rt=load(runtime)
    model=args.model or rt.get('model_profile')
    if model:
        if args.check and runtime.name=='runtime.example.json':
            rt['revision']=MODELS[model]['revision']
        rt=resolve_runtime(rt,model)
        print(MODELS[model]['repo'],rt['revision'],rt['output_dir'],flush=True)
    gpu=str(rt['gpu'] if args.gpu is None else args.gpu)
    os.environ.update(ETCRC_RUN_GPU=gpu, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=gpu)
    print(f'{name} · GPU {gpu}', flush=True)
    if args.check:
        if name=='tree':
            rows=panel('collect',ROOT/rt['data_dir'])
            print('训练 / 验证:',*[sum(q['partition']==s for q in rows) for s in ('train','validation')])
        print(METHODS[name][0],len(panel('evaluation',ROOT/rt['data_dir'])),'test questions');return
    directory=(ROOT/rt['output_dir']/'.jobs'/name).resolve()
    with ExitStack() as stack:
        inherited=os.environ.pop('ETCRC_LOCK_FD',None)
        lock=stack.enter_context(os.fdopen(int(inherited),'a') if inherited is not None else acquire(directory))
        if args.background:
            detach([str(ROOT/'run.py'),name,'--runtime',str(runtime),'--gpu',gpu,*(['--model',model] if model else [])],directory,lock)
            return
        if model:
            runtime=directory/'runtime.json'
            write(runtime,rt)
        os.environ['ETCRC_STATUS_DIR']=str(directory)
        try:
            execute(name,runtime,rt)
        except BaseException as exc:
            status(directory,'stopped',error=str(exc))
            raise
        status(directory,'complete')


def execute(name,runtime,rt):
    if name=='tree':
        stage('collect','collect_trees.py','--runtime',runtime)
        stage('collect','fit_tree.py',runtime)
        out=ROOT/rt['output_dir'];training=out/'training'
        models=load(training/'models.json')['models']
        evaluate('vanilla',runtime,{'ETCRC_VALIDATION':'1','ETCRC_VARIANT':'Vanilla'})
        for m in models:
            evaluate('tree',runtime,{'ETCRC_VALIDATION':'1','ETCRC_VARIANT':m['name'],
                'ETCRC_CHECKPOINT':str(training/m['file'])})
        stage('collect','freeze_tree.py',runtime)
        selected=load(training/'selected.json')
        evaluate('tree',runtime,{'ETCRC_CHECKPOINT':str(training/selected['file'])})
    else:evaluate(name,runtime)
    summary(METHODS[name][0],rt)


if __name__=='__main__':main()

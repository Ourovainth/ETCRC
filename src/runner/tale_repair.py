"""Repair the frozen 8B TALE panel by completing only historical INVALID_BUDGET rows."""
from collections import Counter, defaultdict

from .cli import ROOT, load, panel, write

EXPECTED = {'math': 14, 'aime': 1, 'aime25': 1, 'amc': 1, 'gpqa': 63}
OLD_CORRECT = {'math': 459, 'aime': 18, 'aime25': 14, 'amc': 35, 'gpqa': 77}


def prepare(rt):
    base = ROOT / rt['output_dir']
    source = base / 'TALE'
    manifest = load(source / 'manifest.json')
    settings = load(ROOT / 'configs/prompt_baselines.json')['TALE']
    expected_settings = {k: v for k, v in settings.items() if k != 'budget_parser'}
    if (manifest['prompt_baseline'] != expected_settings or manifest['protocol'] != load(ROOT/'configs/protocol.json')
            or manifest['panel_sha'] != load(ROOT/'configs/panels.json')
            or manifest['model_revision'] != rt['revision']
            or rt['revision'] != '2069b3fae1114555f3c020c81410e51fa0f656f2'):
        raise ValueError('Expected the original Qwen3-8B TALE run and model revision')
    arr = panel('TALE', ROOT / rt['data_dir'])
    targets, counts, correct = {}, Counter(), Counter()
    for i, q in enumerate(arr):
        key = f'{i:04}'
        directory = source / key
        r, g = load(directory/'result.json'), load(directory/'grade.json')
        if (r['method'] != 'TALE' or r['qid'] != q['question_id'] or g['qid'] != r['qid']
                or g['termination'] != r['termination'] or g['correct'] not in (0, 1)
                or any(g[k] != r[k] for k in ('G_main','G_probe','G_estimate'))):
            raise ValueError(f'Inconsistent original result/grade at {key}')
        correct[q['dataset']] += g['correct']
        if r['termination'] != 'INVALID_BUDGET':
            continue
        requests = load(directory/r['attempt']/'requests.json')
        if (g['correct'] != 0 or r['G_main'] != 0 or r['estimated_budget'] not in (None, 0)
                or len(requests) != 1 or requests[0]['stage'] != 'estimate'
                or len(requests[0]['ids']) != r['G_estimate'] or not requests[0]['ids']):
            raise ValueError(f'Invalid original estimate evidence at {key}')
        targets[key] = dict(qid=r['qid'], dataset=q['dataset'], request=requests[0])
        counts[q['dataset']] += 1
    if len(arr) != 798 or counts != EXPECTED or correct != OLD_CORRECT:
        raise ValueError(f'Historical panel mismatch: {counts}, {correct}')
    return dict(source_manifest=manifest, targets=targets)


def summarize(rt, plan, dst):
    groups = defaultdict(list)
    detail = []
    for i, q in enumerate(panel('TALE', ROOT / rt['data_dir'])):
        key = f'{i:04}'
        repaired = key in plan['targets']
        folder = (dst if repaired else ROOT/rt['output_dir'])/'TALE'/key
        r, g = load(folder/'result.json'), load(folder/'grade.json')
        if (r['qid'] != q['question_id'] or g['qid'] != r['qid']
                or (repaired and (r['termination'] not in ('EOS', 'MAX_NEW_TOKENS') or r['G_main'] <= 0))):
            raise ValueError(f'Incomplete repair at {key}')
        row = dict(qid=r['qid'], dataset=q['dataset'], repaired=repaired, correct=g['correct'],
                   G_main=r['G_main'], G_estimate=r['G_estimate'], estimated_budget=r['estimated_budget'],
                   termination=r['termination'])
        detail.append(row)
        groups[q['dataset']].append(row)
    summary = {}
    for group, rows in {**groups, 'overall': detail}.items():
        n = len(rows)
        pending = sum(r['correct'] is None for r in rows)
        correct = sum(r['correct'] or 0 for r in rows)
        summary[group] = dict(questions=n, repaired=sum(r['repaired'] for r in rows),
                              confirmed_correct=correct, pending_review=pending,
                              accuracy=None if pending else correct/n,
                              mean_main_tokens=sum(r['G_main'] for r in rows)/n,
                              mean_total_tokens=sum(r['G_main']+r['G_estimate'] for r in rows)/n)
    write(dst/'merged_rows.json', detail)
    write(dst/'merged_summary.json', summary)
    return summary


def run(rt, stage):
    dst = (ROOT/rt['output_dir']/'tale-repair-80').resolve()
    plan = prepare(rt)
    dst.mkdir(parents=True, exist_ok=True)
    path = dst/'plan.json'
    if path.exists() and load(path) != plan:
        raise ValueError('Source estimates changed since previous repair')
    write(path, plan)
    runtime = dst/'runtime.json'
    write(runtime, dict(rt, output_dir=str(dst)))
    stage('eval','run_tale.py','--runtime',runtime,'--repair-plan',path)
    stage('grade','grade_results.py','--runtime',runtime,'--method','TALE')
    print(summarize(rt, plan, dst)['overall'], flush=True)

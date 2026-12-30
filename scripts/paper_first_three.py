"""Summarize previously verified E1 baseline rounds without changing a sealed campaign."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from runner.paper_campaign import SIZES
from runner.paper_fidelity_receipt import BASELINES
from runner.paper_repeats import REPEATS
from runner.paper_reports import COSTS, macro_average, summarize_dataset
from runner.paper_store import csv_rows, digest, json_rows, read

# Match the shipped four-round version at 4d59102, including the corrected GPQA-D panel.
PREVIOUS = '6496e475106795798710f9280873c44c894bea76b839fcb2192b45e3e240d84d'


def summarize(root):
    lock = read(root / 'release/lock.json')
    folder = root / 'reports/E1'
    info = read(folder / 'summary.json')
    rows = json_rows(folder / 'rounds.jsonl')
    if (lock['source_digest'] != PREVIOUS or digest(lock['inputs']) != PREVIOUS
            or info['release_digest'] != PREVIOUS or info['complete_rounds'] != len(rows)):
        raise ValueError('Expected an E1 report from the verified four-round release 4d59102')
    configs = {c['config_id']: c for c in csv_rows('RUN_MATRIX.csv') if c['experiment_owner'] == 'E1'}
    retired = {'deepseek-r1-distill-qwen-14b', 'deepseek-r1-distill-qwen-32b'}
    groups = defaultdict(dict)
    for row in rows:
        cfg, ds, r = row['config_id'], row['dataset'], row['repeat']
        if cfg not in configs and row['model_key'] in retired:
            continue  # Historical reports may include models outside the current E1 panel.
        c = configs[cfg]
        if row['method'] != c['method'] or row['model_key'] != c['model_key']:
            raise ValueError('Inconsistent baseline identity')
        if c['method'] not in BASELINES or r == 4 or ds not in SIZES:
            continue
        n = SIZES[ds]
        bucket = groups[cfg, ds]
        if (type(r) is not int or r not in REPEATS or r in bucket or row['questions'] != n
                or not 0 <= row['correct'] <= n or row['accuracy_pct'] != 100 * row['correct'] / n
                or row['total_tokens_per_question'] != sum(row[k] for k in COSTS) / n
                or row['truncation_rate'] != row['main_budget_truncations'] / n):
            raise ValueError(f'Invalid or duplicate round for {cfg}/{ds}/{r}')
        bucket[r] = row
    out = {}
    for cfg in sorted({cfg for cfg, _ in groups}):
        cells, missing = {}, {}
        for ds in SIZES:
            bucket = groups[cfg, ds]
            if set(bucket) == set(REPEATS):
                cells[ds] = summarize_dataset([bucket[r] for r in REPEATS])
            else:
                missing[ds] = sorted(set(REPEATS) - set(bucket))
        out[cfg] = dict(datasets=cells, missing=missing, macro=None if missing else macro_average(cells))
    return dict(source_campaign=info['campaign'], source_release=PREVIOUS, repeat_ids=list(REPEATS),
                scope='E1 direct baselines, derived from prior reports only', results=out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('campaign_root', type=Path)
    print(json.dumps(summarize(parser.parse_args().campaign_root), ensure_ascii=False, indent=2, allow_nan=False))

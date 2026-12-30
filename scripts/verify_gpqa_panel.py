"""Audit the frozen paper option mapping against an independently obtained official CSV."""
import argparse
import json
from pathlib import Path
from runner.paper_gpqa import freeze_manifest,materialize
from runner.paper_store import contract
from runner.profiles import ROOT,PAPER_DIR

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--official-csv',type=Path,required=True)
    p.add_argument('--data-dir',type=Path,default=ROOT/'data')
    a=p.parse_args();panels=contract()['panels'];rev=panels['gpqa_options_revision']
    regenerated=freeze_manifest(a.data_dir/rev['legacy_evaluation_file'],a.official_csv,PAPER_DIR/rev['strata_file'])
    if regenerated!=json.loads((PAPER_DIR/rev['manifest']).read_bytes()):raise ValueError('Official-source mapping differs')
    materialize(a.data_dir,PAPER_DIR,panels,check=True)
    print('198/198 source records, correct option texts and permutations verified.')

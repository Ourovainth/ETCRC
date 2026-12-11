"""Keep the frozen Transformers tokenizer and collection grader in their original environment."""

import json
import sys
from pathlib import Path
from transformers import AutoTokenizer
from runner.cli import ROOT, check_model, encode, load, panel
from treecore.math500_policy import grade_math500, grade_paper_leaf

if sys.argv[1:] == ['--paper-grader']:
    for line in sys.stdin:
        print(json.dumps(grade_paper_leaf(*json.loads(line))), flush=True)
    sys.exit(0)

rt = load(Path(sys.argv[1]))
from runner.profiles import protocol

cfg = protocol(rt)
tok = AutoTokenizer.from_pretrained(rt["model_path"], local_files_only=True)
check_model(Path(rt["model_path"]), cfg, tok)
rows = panel("collect", ROOT / rt["data_dir"])


def send(value):
    print(json.dumps(value), flush=True)


send({q["question_id"]: encode(tok, cfg, q["question"]) for q in rows})
for line in sys.stdin:
    args = json.loads(line)
    send(grade_math500(*args))

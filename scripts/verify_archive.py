"""Read-only replay of saved legacy K3 or paper K1–K5 targets and five-dataset summaries."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run import build_summary
from runner.cli import load
from treecore.tree_pilot import PAPER_DEN
from treecore.tree_pilot_analysis import ViewTree
from treecore.value_dataset import file_sha


def verify_tree(result):
    receipt = load(result)
    folder = result.parent / receipt["attempt"]
    view = folder / "view.json"
    checksum = file_sha(view)
    if (checksum != load(folder / "COMPLETE.json")["view_sha256"]
            or receipt.get("archive_sha256", checksum) != checksum):
        raise ValueError(f"Changed tree in {folder}")
    data = load(view)
    tree = ViewTree(data)
    if tree.denominator == PAPER_DEN:
        if tree.depth not in (1, 2, 3, 4, 5):
            raise ValueError(f"Expected a K1–K5 paper tree at {folder}")
    elif tree.depth != 3:
        raise ValueError(f"Expected K3 at {folder}")
    return tree.verify_targets()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--trees", type=Path, nargs="+", metavar="RESULT_JSON")
    group.add_argument("--grades", type=Path, metavar="METHOD_DIRECTORY")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    if args.trees:
        print(
            json.dumps(
                dict(
                    trees=len(args.trees),
                    labels=sum(verify_tree(p) for p in args.trees),
                )
            )
        )
    else:
        report = build_summary(
            args.grades.name,
            dict(
                output_dir=str(args.grades.resolve().parent),
                data_dir=str(args.data_dir.resolve()),
            ),
        )
        print(json.dumps(report, indent=2))

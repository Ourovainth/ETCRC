"""Read-only replay of saved K3 targets and five-dataset summaries."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run import build_summary
from runner.cli import load
from treecore.tree_pilot import DEN
from treecore.tree_pilot_analysis import ViewTree
from treecore.value_dataset import file_sha


def verify_tree(result):
    folder = result.parent / load(result)["attempt"]
    view = folder / "view.json"
    if file_sha(view) != load(folder / "COMPLETE.json")["view_sha256"]:
        raise ValueError(f"Changed tree in {folder}")
    data = load(view)
    tree = ViewTree(data)
    if tree.depth != 3:
        raise ValueError(f"Expected K3 at {folder}")
    count = 0
    for prefix in ("Q", "V"):
        for row in data[prefix.lower() + "_labels"]:
            best = tree.best(row["node_id"], row["h"], row.get("action"))
            expected = (
                best["R"],
                best["L"],
                best["R"] - best["L"] / DEN,
                best["carrier_id"],
                list(best["actions"]),
            )
            actual = (
                row[prefix + "_R"],
                row[prefix + "_L"],
                row[prefix + "_J"],
                row["selected_carrier_id"],
                row["actual_actions"],
            )
            if expected != actual:
                raise ValueError(
                    f"Changed {prefix} target in {folder} at {row['node_id']}"
                )
            count += 1
    return count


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

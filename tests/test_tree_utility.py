"""CPU-only regressions for the utility carried by a physical tree and its views."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from paper_test_host import fixture_collection
from test_paper_tree import FakeEngine, TestGraderFixture
from runner import paper_tree as pt
from runner.profiles import PAPER_MODELS
from scripts.verify_archive import verify_tree
from treecore.tree_pilot import DEN, PAPER_DEN, finite, terminal
from treecore.tree_pilot_analysis import ViewTree


class TreeUtilityTest(unittest.TestCase):
    def test_terminal_and_recursive_targets(self):
        self.assertEqual((DEN, PAPER_DEN), (20480, 40960))
        legacy = terminal(1, 9, "tail")
        self.assertEqual((legacy["J"], legacy["utility_units"]), (1 - 9 / 20480, 20471))
        with self.assertRaises(ValueError):
            terminal(1, 9, "tail", denominator=0)

        def baseline(node):
            return terminal(1, 7, node, denominator=PAPER_DEN)

        def edge(node, action):
            if node == "root" and action == "A":
                return dict(destination_node_id="child", local_tokens=2)
            return dict(destination_node_id=None, terminal_correct=int(action == "A"),
                        local_tokens=3, carrier_id="end")

        memo = {}
        for h in (1, 2):
            v = finite("root", h, baseline, edge, memo, denominator=PAPER_DEN)
            length = 9 if h == 1 else 5
            self.assertEqual(v["V"]["J"], 1 - length / 40960)
            self.assertEqual(v["V"]["utility_units"], 40960 - length)
            self.assertEqual(v["Q"]["S"]["J"], -3 / 40960)
        self.assertEqual(memo["child", 0]["V"]["J"], 1 - 7 / 40960)

    def _archive(self, depth):
        base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        root = base / "archive"
        self.enterContext(patch.dict(PAPER_MODELS, {"toy": dict(revision="abc", hidden_size=40)}))
        runtime, origin = fixture_collection(base)
        row = dict(question_id="0", group_id="0", partition="train", reference="1", difficulty_level=1)
        profile = dict(hidden_size=40, trigger_ids=[0], close_think_id=2, eos_ids=[3])
        with patch.object(pt, "NaturalEngine", FakeEngine), patch.object(pt, "Grader", TestGraderFixture):
            pt.collect(runtime, root, [row], **origin, model_key="toy", profile=profile, depth=depth,
                       encode_prompt=lambda tok, q: [4])
        result = root / "0000/result.json"
        folder = result.parent / pt.read(result)["attempt"]
        return root, result, folder, pt.read(folder / "view.json")

    def test_paper_archive_and_all_depth_views(self):
        root, result, _, data = self._archive(4)
        for record in [data, pt.read(root / "manifest.json"),
                       *(pt.read(root / f"views/k{k}/0000.json") for k in range(1, 5))]:
            self.assertEqual(record["utility_length_denominator"], 40960)
        self.assertTrue(any(v["h"] == 0 for v in data["v_labels"]))
        for prefix in ("Q", "V"):
            for row in data[prefix.lower() + "_labels"]:
                self.assertEqual(row[prefix + "_J"], row[prefix + "_R"] - row[prefix + "_L"] / 40960)
        self.assertEqual(verify_tree(result), len(data["q_labels"]) + len(data["v_labels"]))
        for prefix in ("Q", "V"):
            damaged = copy.deepcopy(data)
            rows = damaged[prefix.lower() + "_labels"]
            row = next(v for v in rows if prefix == "Q" or v["h"] == 0)
            row[prefix + "_J"] = row[prefix + "_R"] - row[prefix + "_L"] / 20480
            with self.assertRaisesRegex(ValueError, f"Changed {prefix} target"):
                ViewTree(damaged).verify_targets()
            rows.remove(row)
            with self.assertRaisesRegex(ValueError, f"Missing {prefix}"):
                ViewTree(damaged).verify_targets()

    def test_replay_unmarked_k3_with_historical_scale_only(self):
        _, result, folder, data = self._archive(3)
        data.pop("utility_length_denominator")
        self.assertEqual(ViewTree(data).denominator, 20480)
        with self.assertRaisesRegex(ValueError, "denominator"):
            pt.extract_view(data, 3)
        with self.assertRaisesRegex(ValueError, "Changed"):
            ViewTree(data).verify_targets()
        for prefix in ("Q", "V"):
            for row in data[prefix.lower() + "_labels"]:
                row[prefix + "_J"] = row[prefix + "_R"] - row[prefix + "_L"] / 20480
        # Simulate a pre-upgrade archive with its original, unmarked view.
        view = folder / "view.json"
        view.write_text(json.dumps(data))
        result.write_text(json.dumps(dict(attempt=folder.name)))
        complete = folder / "COMPLETE.json"
        complete.write_text(json.dumps(dict(pt.read(complete), view_sha256=pt.file_sha(view))))
        self.assertGreater(verify_tree(result), 0)
        with self.assertRaisesRegex(ValueError, "denominator"):
            ViewTree(dict(data, utility_length_denominator=999))

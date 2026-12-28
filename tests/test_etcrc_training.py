"""Synthetic, CPU-only coverage of the dynamic controller training contract."""
import json
import unittest

import numpy as np
import torch

from runner import etcrc as ec
from runner.policy import path_probabilities


def fixture(ids=(0, 2, 3, 5, 6), count=7, width=9, depth=3):
    """Each root has a short A path and a two-decision S branch, or just A/S for K1."""
    nodes, leaves, paths, actions, rewards = [], [], [], [], []
    for q in ids:
        root = len(nodes)
        nodes.extend([q] * (1 if depth == 1 else 2))
        for seq in (("A", "S") if depth == 1 else ("A", "SA", "SS")):
            leaves.append(q)
            paths.append([root+i for i in range(len(seq))] + [-1] * (depth-len(seq)))
            actions.append([a == "S" for a in seq] + [False] * (depth-len(seq)))
            rewards.append(float(seq.endswith("S")) - (q + len(seq)) * ec.LAMBDA_TRAIN)
    n = len(nodes)
    x = torch.arange(n * width, dtype=torch.float32).reshape(n, width).cos()
    j = torch.arange(n)
    context = ec.features(123*j, j.float()/2, j % 3, torch.nn.functional.one_hot(j % 4, 4))
    indices = torch.tensor(paths)
    return dict(x=x, context=context, plan=[indices, torch.tensor(actions), indices >= 0],
                returns=torch.tensor(rewards, dtype=torch.float64), node_questions=nodes,
                leaf_questions=leaves, question_count=count, epochs=(1,), seed=2026110401)


class DynamicTrainingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)

    def test_recipe_and_explicit_precision(self):
        recipe = ec.recipe()
        self.assertEqual(json.loads(json.dumps(recipe, allow_nan=False)), recipe)
        self.assertEqual(recipe["candidate_epochs"], [40, 160, 600])
        self.assertEqual(recipe["selection"], "max_validation_utility_then_earliest")
        self.assertEqual(recipe["lambda_train"], 1 / 40960)
        self.assertEqual(recipe["features"][-4:], ["wait", "but", "alternatively", "hmm"])
        old = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.bfloat16)
            net = ec.network(37)
            self.assertTrue(all(t.dtype == torch.float32 for t in net.parameters()))
            self.assertEqual([tuple(t.shape) for t in net.parameters()], [(16, 37), (16,), (1, 16), (1,)])
        finally:
            torch.set_default_dtype(old)

    def test_protocol_rejects_mismatched_utility_and_threshold(self):
        from runner.paper_store import contract
        training = contract()["training"]
        ec.check_training(training, 2026110401)
        for key in ("utility_length_denominator", "threshold_epochs", "mlp_width", "candidates"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                ec.check_training(dict(training, **{key: 0}), 2026110401)

    def test_feature_order_and_bounded_shift(self):
        step = torch.tensor([0, 4915, 9829, 1])
        x = ec.features(step, torch.tensor([-1., 0., 1., 2.]), torch.arange(4), torch.eye(4))
        expected = np.column_stack((step.numpy()/9830, np.log1p([0, 0, 1, 2]),
                                    np.log1p(np.arange(4)), np.eye(4)))
        np.testing.assert_allclose(x.numpy(), expected, rtol=1.e-6)
        center, spread, coef = torch.ones(7)/4, torch.ones(7)/10, torch.arange(8).float()/10
        z = np.clip((expected - .25)/.1, -4., 4.)
        expected_shift = 2*np.tanh((z @ coef[:-1].numpy() + .7)/2)
        actual = ec.shift(x, center, spread, coef)
        np.testing.assert_allclose(actual.numpy(), expected_shift, atol=5.e-7)
        self.assertTrue((actual.abs() <= 2).all())
        with self.assertRaises(ValueError):
            ec.features(step, step, step, torch.eye(3))

    def test_snapshots_match_single_epoch_and_expected_loss(self):
        case = fixture(ids=(0, 2), count=3, depth=4, width=7)
        case["epochs"] = ec.EPOCHS
        before = torch.random.get_rng_state()
        checkpoints, loss = ec.fit_heads(**case)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertEqual(len(loss), 600)
        self.assertEqual(tuple(checkpoints), (40, 160, 600))
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(case["seed"])
            initial = ec.network(7)(case["x"]).flatten()
            mass = path_probabilities(initial, *case["plan"])
            self.assertAlmostEqual(loss[0], float(-(mass.detach() * case["returns"]).sum() / 2))
        case["epochs"] = (160,)
        single, first = ec.fit_heads(**case)
        self.assertEqual(loss[:160], first)
        for key in ("coef", "center", "spread"):
            self.assertTrue(torch.equal(checkpoints[160][key], single[160][key]))
        for key, value in single[160]["weights"].items():
            self.assertTrue(torch.equal(value, checkpoints[160]["weights"][key]))
        self.assertFalse(torch.equal(checkpoints[40]["weights"]["0.weight"],
                                     checkpoints[600]["weights"]["0.weight"]))

    def test_fold_excludes_all_nodes_and_rewards_of_a_question(self):
        case = fixture()
        plan, nodes, leaves = ec._validate(*(case[k] for k in (
            "x", "context", "plan", "returns", "node_questions", "leaf_questions", "question_count")))
        def scores():
            return ec._out_of_fold(case["x"], plan, case["returns"], nodes, leaves,
                                   case["question_count"], (3,), case["seed"])[3]
        with torch.random.fork_rng(devices=[]):
            original = scores()
            case["returns"][0] += 100.
            changed = scores()
        self.assertTrue(torch.equal(original[nodes == 0], changed[nodes == 0]))
        self.assertFalse(torch.equal(original, changed))

    def test_singleton_fixture_has_label_free_prior_but_real_panel_fails_closed(self):
        case = fixture(ids=(1,), count=2, depth=1)
        nodes, leaves = np.array(case["node_questions"]), np.array(case["leaf_questions"])
        scores = ec._out_of_fold(case["x"], case["plan"], case["returns"], nodes, leaves,
                                 2, (40, 160), case["seed"])
        self.assertTrue(all(v.tolist() == [0.] for v in scores.values()))
        result, _ = ec.fit_heads(**case)
        self.assertTrue((result[1]["spread"] > 0).all())
        case["question_count"] = 500
        with self.assertRaisesRegex(ValueError, "eligible"):
            ec.fit_heads(**case)

    def test_bad_inputs(self):
        for reason in ("cross", "padding", "empty", "out_of_range", "missing_leaf", "nan", "family",
                       "returns", "epoch", "wrong_width"):
            with self.subTest(reason=reason), self.assertRaises(ValueError):
                case = fixture()
                paths, actions, mask = case["plan"]
                if reason == "cross":
                    paths[1, 1] = 2
                elif reason == "padding":
                    mask[0, 2], paths[0, 2] = True, 0
                elif reason == "empty":
                    mask[0, 0] = False
                elif reason == "out_of_range":
                    case["node_questions"][0] = case["question_count"]
                elif reason == "missing_leaf":
                    actions[1, 1] = True
                elif reason == "nan":
                    case["x"][0, 0] = float("nan")
                elif reason == "family":
                    case["context"][0, 3:] = 0.
                elif reason == "returns":
                    case["returns"][0] = float("inf")
                elif reason == "epoch":
                    case["epochs"] = (1, 1)
                elif reason == "wrong_width":
                    case["context"] = case["context"][:, :-1]
                ec.fit_heads(**case)


if __name__ == "__main__":
    unittest.main()

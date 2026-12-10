import unittest
from runner.profiles import execution_settings


class ExecutionTest(unittest.TestCase):
    def test_profiles_resume_and_method_routing(self):
        runtime = {"model_profile": "qwen3-8b"}
        self.assertIsNone(execution_settings({}, "collect"))
        self.assertIsNone(execution_settings(runtime, "collect", {"protocol": {}}))
        self.assertEqual(execution_settings(runtime, "collect")["batch_size"], 8)
        for method in ("DEER", "CGRS"):
            prior = execution_settings(runtime, method)
            self.assertEqual(prior["batch_size"], 4)
            prior["batch_size"] = 2
            self.assertEqual(
                execution_settings(runtime, method, {"executor": prior}), prior
            )
        for method in ("VanillaRatio06", "TALE", "NoThinking", "FullHiddenLinearTree"):
            self.assertIsNone(execution_settings(runtime, method))
        with self.assertRaises(ValueError):
            execution_settings(dict(runtime, deer_batch_size=8), "DEER")
        self.assertIsNone(
            execution_settings(dict(runtime, execution_mode="reference"), "collect")
        )

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from benchmark.plan import ENGINES, build_plan, write_plan
from benchmark.statistics import exact_mcnemar_pvalue, holm_adjust, wilson_interval, bootstrap_latency
from benchmark.engines import make_single_thread_session_factory

ROOT = Path(__file__).resolve().parents[1]


class BenchmarkPlanTests(unittest.TestCase):
    def test_plan_is_deterministic_and_complete(self):
        first = build_plan(ROOT / "datasets", seed=77)
        second = build_plan(ROOT / "datasets", seed=77)
        self.assertEqual(first, second)
        self.assertEqual(first["test_count"], 200)
        self.assertEqual(len(first["cold_start_blocks"]), 10)
        self.assertEqual(len(first["hot_rounds"]), 5)
        for block in first["cold_start_blocks"]:
            self.assertEqual(set(block["engine_order"]), set(ENGINES))
        for round_info in first["hot_rounds"]:
            self.assertEqual(set(round_info["engine_order"]), set(ENGINES))
            self.assertEqual(len(round_info["image_order"]), 200)
            self.assertEqual(len(set(round_info["image_order"])), 200)

    def test_plan_hash_is_stable(self):
        plan = build_plan(ROOT / "datasets", seed=91)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "plan.json"
            digest_a = write_plan(path, plan)
            digest_b = write_plan(path, plan)
        self.assertEqual(digest_a, digest_b)
        self.assertEqual(len(digest_a), 64)


class BenchmarkStatisticsTests(unittest.TestCase):
    def test_wilson_interval(self):
        low, high = wilson_interval(180, 200)
        self.assertLess(low, 0.9)
        self.assertGreater(high, 0.9)

    def test_exact_mcnemar(self):
        self.assertEqual(exact_mcnemar_pvalue(0, 0), 1.0)
        self.assertAlmostEqual(exact_mcnemar_pvalue(10, 0), 2 / 1024)

    def test_holm_adjustment_is_monotonic_in_rank(self):
        adjusted = holm_adjust([0.01, 0.04, 0.03])
        self.assertEqual(adjusted, [0.03, 0.06, 0.06])

    def test_cluster_bootstrap_requires_five_repeats_per_image(self):
        left = {f"{i:03d}": [100 + i] * 5 for i in range(200)}
        right = {f"{i:03d}": [200 + i] * 5 for i in range(200)}
        result = bootstrap_latency(left, right, iterations=30, seed=5)
        self.assertEqual(result["iterations"], 30)
        self.assertLess(result["difference_left_minus_right"]["mean_ns"]["estimate_ns"], 0)
        left["000"] = [100]
        with self.assertRaises(ValueError):
            bootstrap_latency(left, right, iterations=5)


class BenchmarkAdapterTests(unittest.TestCase):
    def test_onnx_session_options_are_injected_without_changing_factory_signature(self):
        class Options:
            intra_op_num_threads = 0
            inter_op_num_threads = 0

        class Session:
            def get_providers(self):
                return ["CPUExecutionProvider"]

        class FakeOrt:
            SessionOptions = Options

            @staticmethod
            def InferenceSession(*args, **kwargs):
                return Session()

        records = []
        original, configured = make_single_thread_session_factory(FakeOrt, records)
        session = configured("model.onnx", providers=["CPUExecutionProvider"])
        self.assertIsNotNone(session)
        self.assertEqual(records[0]["intra_op_num_threads"], 1)
        self.assertEqual(records[0]["inter_op_num_threads"], 1)
        self.assertEqual(records[0]["providers"], ["CPUExecutionProvider"])
        self.assertIs(FakeOrt.InferenceSession, original)
        with self.assertRaisesRegex(RuntimeError, "own SessionOptions"):
            configured("model.onnx", sess_options=Options())


if __name__ == "__main__":
    unittest.main()

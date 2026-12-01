from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from benchmark.plan import ENGINES, build_plan, write_plan, load_pilot_ids, load_test_ids
from benchmark.statistics import exact_mcnemar_pvalue, holm_adjust, wilson_interval, bootstrap_latency
from benchmark.engines import make_single_thread_session_factory
from benchmark.runner import WorkerLineReader, _send_batch
from benchmark.worker import normalize_prediction
from benchmark.environment import summarize_window, assert_no_throttle, EnvironmentGuard
from benchmark.cpu_control import snapshot_cpu, apply_cpu, check_cpu, restore_cpu
from unittest.mock import patch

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
        self.assertEqual(len({block["image_id"] for block in first["cold_start_blocks"]}), 1)
        for round_info in first["hot_rounds"]:
            self.assertEqual(set(round_info["engine_order"]), set(ENGINES))
            self.assertEqual(len(round_info["image_order"]), 200)
            self.assertEqual(len(set(round_info["image_order"])), 200)

    def test_validation_pilot_is_separate_and_fixed(self):
        plan = build_plan(ROOT / "datasets", seed=77, validation_pilot=True)
        ids = load_pilot_ids(ROOT / "datasets")
        self.assertEqual(len(ids), 20)
        self.assertFalse(set(ids) & set(load_test_ids(ROOT / "datasets")))
        self.assertEqual(plan["test_count"], 0)
        self.assertEqual(plan["dataset_split"], "validation")
        self.assertEqual(len(plan["cold_start_blocks"]), 2)
        self.assertEqual(len(plan["hot_rounds"]), 5)
        for row in plan["hot_rounds"]:
            self.assertEqual(set(row["image_order"]), set(ids))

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



@unittest.skipUnless(os.name == "posix", "Benchmark pipe protocol requires POSIX")
class BenchmarkProtocolTests(unittest.TestCase):
    def test_coalesced_prediction_and_completion(self):
        # One write deliberately puts both messages into the pipe before the
        # parent reads. The child stays alive, so EOF cannot mask the old bug.
        child = (
            "import os, sys, json\n"
            "command = json.loads(sys.stdin.readline())\n"
            "rows = [{'type':'prediction','image_id':'synthetic','prediction':'0123'} "
            "for _ in command['paths']]\n"
            "rows.append({'type':'batch_complete','count':len(rows)})\n"
            "os.write(1, (chr(10).join(json.dumps(x) for x in rows)+chr(10)).encode())\n"
            "sys.stdin.readline()\n"
        )
        with subprocess.Popen([sys.executable, "-c", child], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE) as process:
            try:
                process._benchmark_reader = WorkerLineReader(process.stdout)
                observed = []
                rows = _send_batch(process, [Path("synthetic.jpg")], observed.append, timeout=3)
                self.assertEqual(rows, observed)
                self.assertEqual(rows[0]["prediction"], "0123")
                self.assertIsNone(process.poll())
            finally:
                process.stdin.close()
                process.wait(timeout=5)

    def test_many_messages_and_fragmented_utf8(self):
        read_fd, write_fd = os.pipe()
        with os.fdopen(read_fd, "rb") as stream:
            reader = WorkerLineReader(stream)
            try:
                for chunk in (b"first\nsec", b"ond\n", "中文\n".encode("utf-8")):
                    os.write(write_fd, chunk)
                self.assertEqual(reader.read_line(1), "first\n")
                self.assertEqual(reader.read_line(1), "second\n")
                self.assertEqual(reader.read_line(1), "中文\n")
                with self.assertRaises(TimeoutError):
                    reader.read_line(0.02)
                os.write(write_fd, b"partial")
            finally:
                os.close(write_fd)
            with self.assertRaisesRegex(RuntimeError, "incomplete protocol"):
                reader.read_line(1)

    def test_clean_eof(self):
        read_fd, write_fd = os.pipe()
        os.close(write_fd)
        with os.fdopen(read_fd, "rb") as stream:
            self.assertEqual(WorkerLineReader(stream).read_line(1), "")

class BenchmarkContractTests(unittest.TestCase):
    def test_normalization_preserves_zero_and_rejects_non_string(self):
        self.assertEqual(normalize_prediction(" 0123\n"), ("0123", " 0123\n", None))
        self.assertEqual(normalize_prediction(1234)[2], "invalid_prediction_type")
        self.assertEqual(normalize_prediction("１２３４")[2], "invalid_prediction_format")

    def test_stability_windows_and_limits(self):
        def samples(load, final_temp=66000, end=120, cpu0=0):
            loads = {0: cpu0, 1: 20, 2: load, 3: 30}
            return [(t, {cpu: (100*t, (100-loads[cpu])*t)
                         for cpu in range(4)}, final_temp if t == end else 66000)
                    for t in range(end+1)]
        self.assertTrue(summarize_window(samples(5, 79000, cpu0=10))["ready"])
        self.assertFalse(summarize_window(samples(6))["ready"])
        self.assertFalse(summarize_window(samples(0, 81000))["ready"])
        self.assertFalse(summarize_window(samples(0, cpu0=11))["ready"])
        self.assertFalse(summarize_window(samples(0, end=119))["ready"])

    def test_guard_enforces_rolling_window_across_short_batches(self):
        ticks = {cpu: (6000, 6000) for cpu in range(4)}
        baseline = {"counter": 0}
        with patch("benchmark.environment.throttle_counters", return_value=baseline), \
             patch("benchmark.environment.package_temperature", return_value=70000), \
             patch("benchmark.environment.time.monotonic", return_value=60), \
             patch("benchmark.environment.cpu_ticks", return_value={**ticks, 2: (6000, 5700)}):
            guard = EnvironmentGuard(baseline, {}, [(0, {cpu: (0, 0) for cpu in range(4)}, 66000)])
            guard._sample()
            self.assertEqual(guard.summary["cpu2_60s_max_percent"], 5.0)
        with patch("benchmark.environment.throttle_counters", return_value=baseline), \
             patch("benchmark.environment.package_temperature", return_value=70000), \
             patch("benchmark.environment.time.monotonic", return_value=61), \
             patch("benchmark.environment.cpu_ticks", return_value={**ticks, 2: (6100, 5700)}):
            with self.assertRaisesRegex(RuntimeError, "rolling utilization"):
                guard._sample()

    def test_throttle_change_is_rejected(self):
        assert_no_throttle({"counter": 0}, {"counter": 0})
        with self.assertRaisesRegex(RuntimeError, "throttle"):
            assert_no_throttle({"counter": 0}, {"counter": 1})

class CPUConfigurationTests(unittest.TestCase):
    def fake_host(self, root, turbo="0", maximum="2500000"):
        root = Path(root)
        (root / "intel_pstate").mkdir()
        (root / "intel_pstate/no_turbo").write_text(turbo)
        for number in range(4):
            policy = root / "cpufreq" / f"policy{number}"
            policy.mkdir(parents=True)
            for name, value in {"scaling_governor": "schedutil", "scaling_available_governors": "schedutil performance",
                                "scaling_min_freq": "1200000", "scaling_max_freq": maximum}.items():
                (policy / name).write_text(value)
        return root

    def test_apply_and_restore(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.fake_host(tmp)
            original = snapshot_cpu(root)
            active = apply_cpu(original)
            self.assertEqual(active["no_turbo"], "1")
            check_cpu(active)
            self.assertEqual(restore_cpu(original), [])
            self.assertEqual(snapshot_cpu(root), original)

    def test_failed_apply_is_restorable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.fake_host(tmp, maximum="3100000")
            original = snapshot_cpu(root)
            # Mock filesystem has no automatic kernel frequency clamping.
            with self.assertRaisesRegex(RuntimeError, "Non-turbo maximum"):
                apply_cpu(original)
            self.assertEqual(restore_cpu(original), [])
            self.assertEqual(snapshot_cpu(root), original)

    def test_detect_changed_turbo_and_restore_already_disabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.fake_host(tmp, turbo="1")
            original = snapshot_cpu(root)
            active = apply_cpu(original)
            (root / "intel_pstate/no_turbo").write_text("0")
            with self.assertRaisesRegex(RuntimeError, "Turbo unexpectedly enabled"):
                check_cpu(active)
            self.assertEqual(restore_cpu(original), [])
            self.assertEqual(snapshot_cpu(root), original)

    def test_restore_frequency_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.fake_host(tmp, maximum="3100000")
            original = snapshot_cpu(root)
            (root / "intel_pstate/no_turbo").write_text("1")
            for policy in original["policies"]:
                (Path(policy) / "scaling_max_freq").write_text("2500000")
            self.assertEqual(restore_cpu(original), [])
            self.assertEqual(snapshot_cpu(root), original)


if __name__ == "__main__":
    unittest.main()

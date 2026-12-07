from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from benchmark.plan import ENGINES, build_plan, write_plan, load_pilot_ids, load_test_ids
from benchmark.statistics import exact_mcnemar_pvalue, holm_adjust, wilson_interval, bootstrap_latency, edit_distance, accuracy_details
from benchmark.engines import make_single_thread_session_factory
from benchmark.runner import WorkerLineReader, _send_batch
from benchmark.worker import normalize_prediction
from benchmark.environment import summarize_window, assert_no_throttle, EnvironmentGuard
from benchmark.cpu_control import snapshot_cpu, apply_cpu, check_cpu, restore_cpu
from benchmark.final_preflight import checked_wheels, hashed_requirements, normalized_freeze, verify_ready_model, installed_versions
from benchmark.evidence import check_frozen_run
from benchmark.isolation import sudo_identity
import csv
import hashlib
import json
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
    def test_centered_bootstrap_finite_resolution(self):
        left = {"a": [100]*5, "b": [100]*5}
        right = {"a": [50]*5, "b": [50]*5}
        result = bootstrap_latency(left,right,iterations=99,image_count=2)
        self.assertEqual(result["difference_left_minus_right"]["mean_ns"]["two_sided_bootstrap_p"], .01)
        equal = bootstrap_latency(left,left,iterations=99,image_count=2)
        self.assertEqual(equal["difference_left_minus_right"]["mean_ns"]["two_sided_bootstrap_p"], 1)

    def test_character_and_leading_zero_metrics(self):
        labels = {"a": "0123", "b": "1234", "c": "5555"}
        rows = {"a": {"prediction":"0123", "raw_prediction":" 0123 ", "error":""},
                "b": {"prediction":"", "raw_prediction":"123", "error":"invalid_prediction_format"},
                "c": {"prediction":"", "raw_prediction":"5555", "error":"invalid_prediction_type"}}
        result = accuracy_details(rows, labels)
        self.assertEqual(edit_distance("1234", "123"), 1)
        self.assertEqual(result["character_edit_distance"], 5)
        self.assertEqual(result["leading_zero_accuracy"], 1)
        self.assertEqual(result["error_categories"], {"correct":1,"length_mismatch":1,"invalid_type":1})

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
            def __init__(self, options):
                self.options = options
            def get_session_options(self):
                return self.options
            def get_providers(self):
                return ["CPUExecutionProvider"]

        class FakeOrt:
            SessionOptions = Options

            @staticmethod
            def InferenceSession(*args, **kwargs):
                return Session(args[1] if len(args)>1 else kwargs["sess_options"])

        records = []
        original, configured = make_single_thread_session_factory(FakeOrt, records)
        session = configured(b"synthetic model bytes", providers=["CPUExecutionProvider"])
        self.assertIsNotNone(session)
        self.assertEqual(records[0]["intra_op_num_threads"], 1)
        self.assertEqual(records[0]["inter_op_num_threads"], 1)
        self.assertEqual(records[0]["providers"], ["CPUExecutionProvider"])
        self.assertIs(FakeOrt.InferenceSession, original)
        with self.assertRaisesRegex(RuntimeError, "own SessionOptions"):
            configured(b"synthetic model bytes", sess_options=Options())
        self.assertEqual(records[0]["model"]["bytes"], len(b"synthetic model bytes"))
        configured(b"synthetic model bytes", None, providers=["CPUExecutionProvider"])
        self.assertEqual(len(records), 2)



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

class FinalPreflightTests(unittest.TestCase):
    def test_installed_versions_ignore_origin_serialization(self):
        # Metadata has the same exact version regardless of a PEP 610
        # direct_url.json created by pip when installing a local wheel.
        with patch("benchmark.final_preflight.run", return_value='[["Pillow","13.0.0"],["pip","24.0"]]') as mocked:
            self.assertEqual(installed_versions(Path("python")), {"pillow":"13.0.0", "pip":"24.0"})
            self.assertIn("-I", mocked.call_args.args[0])
        with patch("benchmark.final_preflight.run", return_value='[["Pillow","13.0.0"],["pillow","12.0.0"]]'):
            with self.assertRaises(ValueError):
                installed_versions(Path("python"))

    def test_exact_wheel_lock_rejects_changed_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            wheel = root / "demo-1.0-py3-none-any.whl"
            wheel.write_bytes(b"wheel")
            lock = {"wheel_manifest_complete": True, "pip_freeze_all": ["Demo==1.0"],
                    "wheel_sha256": {wheel.name: {"bytes":5, "sha256":hashlib.sha256(b"wheel").hexdigest()}}}
            self.assertEqual(checked_wheels(lock, root), [wheel])
            self.assertIn("demo==1.0 --hash=sha256:", hashed_requirements(lock))
            self.assertEqual(normalized_freeze(["DEMO==1.0"]), {"demo":"1.0"})
            wheel.write_bytes(b"other")
            with self.assertRaisesRegex(RuntimeError, "Wheel bytes"):
                checked_wheels(lock, root)
            with self.assertRaises(ValueError):
                normalized_freeze(["Demo @ https://example.test"])

    def test_worker_identity_requires_nonroot(self):
        with patch.dict(os.environ, {"SUDO_UID":"1000", "SUDO_GID":"1000"}):
            self.assertEqual(sudo_identity()["user"], 1000)
        with patch.dict(os.environ, {"SUDO_UID":"0", "SUDO_GID":"0"}):
            with self.assertRaises(RuntimeError):
                sudo_identity()

    def test_frozen_plan_and_row_coverage(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dataset = root / "dataset"
            dataset.mkdir()
            (dataset/"manifest.json").write_text((ROOT/"datasets/manifest.json").read_text())
            plan = build_plan(dataset, seed=5, validation_pilot=True)
            plan_sha = write_plan(root/"execution-plan.json",plan)
            metadata = {"seed":5, "execution_plan_sha256":plan_sha,
                        "dataset":{"manifest_sha256":hashlib.sha256((dataset/"manifest.json").read_bytes()).hexdigest()}}
            for name,value in (("run-metadata.json",metadata),("environment.json",{}),("memory.json",{}),("failures.json",{"failures":[]})):
                (root/name).write_text(json.dumps(value))
            hot = [{"engine":e,"round":str(r["round"]),"image_id":i,"prediction":"0123","raw_prediction":"0123","error":""}
                   for r in plan["hot_rounds"] for e in r["engine_order"] for i in r["image_order"]]
            first = [{k:v for k,v in row.items() if k!="round"} for row in hot if row["round"]=="1"]
            lat = [{**{k:row[k] for k in ("engine","round","image_id","error")},"latency_ns":"10"} for row in hot]
            cold = [{"engine":e,"block":str(b["block"]),"order_index":str(j),"image_id":b["image_id"],"cold_start_ns":"100","first_inference_ns":"10"}
                    for b in plan["cold_start_blocks"] for j,e in enumerate(b["engine_order"],1)]
            def write(name, rows):
                with (root/name).open("w",newline="") as stream:
                    writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
            def freeze():
                files = {p.name:{"bytes":p.stat().st_size,"sha256":hashlib.sha256(p.read_bytes()).hexdigest()}
                         for p in root.iterdir() if p.is_file() and p.name!="sha256-manifest.json"}
                (root/"sha256-manifest.json").write_text(json.dumps({"files":files}))
            write("predictions-all-rounds.csv",hot)
            write("predictions.csv",first)
            write("latency.csv",lat)
            write("cold-start.csv",cold)
            freeze()
            self.assertEqual(check_frozen_run(root,dataset,metadata,validation_pilot=True)["hot_rows"],300)
            lat[1]=lat[0].copy()
            write("latency.csv",lat)
            freeze()
            with self.assertRaisesRegex(ValueError,"duplicate or missing"):
                check_frozen_run(root,dataset,metadata,validation_pilot=True)


if __name__ == "__main__":
    unittest.main()

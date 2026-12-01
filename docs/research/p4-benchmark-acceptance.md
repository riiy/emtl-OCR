# P4.2 Benchmark Implementation and Acceptance

**Status: Validation Pilot passed; Final Preflight implementation and physical verification pending. No completed formal Test run.**

## 1. Scope

Implement a reproducible offline comparison of tiny-CNN, ddddOCR 1.4.11 and ddddOCR 1.6.1 on the fixed 200-image Test split, using the dedicated Ubuntu 24.04 x86_64 physical host. The formal benchmark is separate from P4.1 Validation equivalence.

## 2. Implementation inventory

- benchmark/engines.py: tiny-CNN adapter and ddddOCR native-default adapter with ONNX Runtime thread injection.
- benchmark/worker.py: isolated worker process, READY handshake and streamed per-image predictions.
- benchmark/plan.py: deterministic ten-block cold-start and five-round hot execution plan.
- benchmark/monitor.py: independent 10ms RSS monitor with temperature, frequency, CPU 2 utilization and throttle summaries.
- benchmark/runner.py: physical-host preflight, governor lifecycle, cold/hot timing, failure preservation and SHA-256 manifest.
- benchmark/statistics.py: Wilson, exact McNemar, Holm and paired cluster Bootstrap primitives.
- tools/bootstrap_benchmark_envs.py: three independent Python 3.11.* environments, Validation-only smoke inference and post-install environment capture.
- tools/benchmark_preflight.py: read-only host and environment preflight.
- tools/run_benchmark.py: formal prediction-only runner; does not open labels.csv.
- tools/evaluate_benchmark.py: separate label-reading evaluator.
- .github/workflows/p4-benchmark.yml: unit tests and CLI checks; CI does not claim physical Benchmark results.

## 3. Formal acceptance gates

| Gate | Requirement | Current status |
|---|---|---|
| P4.2-01 | Three isolated Python 3.11.* environments install successfully | Not run on the dedicated host |
| P4.2-02 | All three engines initialize and infer on a Validation smoke image | Not run on the dedicated host |
| P4.2-03 | ddddOCR 1.4.11 and 1.6.1 both prove ONNX Runtime intra/inter-op threads = 1 | Adapter implemented; physical environment verification pending |
| P4.2-04 | Read-only host preflight confirms Ubuntu 24.04 x86_64, CPU topology and 200 Test images | Pending physical host |
| P4.2-05 | Ten cold starts per engine, READY boundary and first inference separately recorded | Not run |
| P4.2-06 | One full 200-image warmup and five complete hot rounds per engine | Not run |
| P4.2-07 | 200 first-round predictions per engine, prediction/label separation and SHA-256 freeze | Not run |
| P4.2-08 | Mean/P50/P95, throughput, cold start, first inference and RSS reported | Not run |
| P4.2-09 | Wilson, exact McNemar, Holm and 10,000-iteration paired Bootstrap completed | Not run |
| P4.2-10 | CPU governor and affinity restoration verified; temperature/frequency/throttle summaries archived | Not run |
| P4.2-11 | Failed runs and partial records retained; no automatic resume | Harness implemented; fault injection pending |
| P4.2-12 | Final report, environment locks and SHA-256 manifest committed to Git | Pending formal run |
| P4.2-13 | Independent Review, CI and PR merge | Pending |

## 4. Important boundaries

- P3 remains ACCEPTED WITH EXCEPTION; no P3 threshold or result is changed.
- P4.1 source and Validation acceptance are not modified.
- The Test labels are read only by tools/evaluate_benchmark.py after predictions are frozen.
- No Test result is used to tune any engine.
- The harness's unit tests and GitHub Actions are not substitutes for the physical-host Benchmark.
- This implementation PR does not claim P4.2 final acceptance. Actual benchmark evidence must be generated on the dedicated host, inspected, and committed separately before P4.2 can be closed.

## 5. Final Preflight gates

| Gate | Requirement | Status |
|---|---|---|
| FP-01 | Successful no-Turbo Pilot, 300 hot rows and six cold rows; restore CPU settings | PASS (uploaded Pilot evidence) |
| FP-02 | Exact original locks and rebuilt environments from verified wheel hashes; pip check | Tool implemented; physical verification pending |
| FP-03 | 220/220 decoded agreement with P4.1 reference, 210/220 correct under Python 3.11.11 | Pending physical verification |
| FP-04 | Actual ORT session options, loaded model identity, environment size and idle worker check | Implemented; pending physical verification |
| FP-05 | Evaluator coverage and label identity, centered bootstrap, character/leading-zero/error metrics | Implemented; CI and Pilot re-evaluation pending |
| FP-06 | Private mount/network namespace probe; ordinary non-root workers | Implemented; physical verification pending |
| FP-07 | Independent review, current CI, receipt and final readiness decision | Pending |

Do not run formal Test before FP-02 through FP-07 are verified. Preserve all previous failure evidence and do not tune from Test. The initial smoke-passed environments are retained; the exact rebuilt environments are used for formal execution. Only decoded predictions are compared in FP-03, not preprocessing tensors or logits.

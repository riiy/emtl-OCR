# P4.2 Three-Engine Benchmark Protocol

**Status: implementation harness under review; formal physical-host Benchmark not yet run.**

## 1. Objective and scope

Compare the frozen pure-Python/Pillow tiny-CNN runtime with ddddOCR 1.4.11 and ddddOCR 1.6.1 on the same 200 images in the public fixed Test split. The dataset contains locally generated numeric images; this work does not automate authentication or interact with remote services.

The formal platform is the dedicated Ubuntu 24.04 x86_64 physical host. Python is taken from the host's Ubuntu Python 3.11.* installation. Three isolated virtual environments are created from that same interpreter. Resolved package versions, the CPython executable SHA-256 and hashes for every resolved wheel are captured only after installation and Validation-split smoke inference succeed; no untested transitive dependency lock is prescribed in advance.

## 2. Engines and runtime boundary

| Engine | Runtime | Model/configuration |
|---|---|---|
| tiny-CNN | inference.runtime | committed frozen models/tiny-cnn/weights.bin + JSON metadata; Python standard library + Pillow |
| ddddOCR 1.4.11 | native DdddOcr() defaults | original model, preprocessing and decoder; ONNX Runtime intra/inter-op threads injected as 1 |
| ddddOCR 1.6.1 | native DdddOcr() defaults | original model, preprocessing and decoder; ONNX Runtime intra/inter-op threads injected as 1 |

The ddddOCR adapter temporarily wraps onnxruntime.InferenceSession during ddddOCR construction, supplies SessionOptions(intra_op_num_threads=1, inter_op_num_threads=1), records the actual options and providers, then restores the original factory. It does not edit ddddOCR source or change OCR model/preprocessing/decoding parameters. If no configured ONNX Runtime session is observed, engine initialization fails and no formal run may proceed.

## 3. Environment bootstrap and smoke test

Run python3.11 tools/bootstrap_benchmark_envs.py. It creates three venvs under the ignored local outputs/p4-benchmark/envs/ directory, installs Pillow for tiny-CNN and the exact ddddOCR package versions for the other engines, then runs one inference on a Validation image. The Test labels are not opened. A successful environment record contains pip freeze --all, Python/platform identity, package versions and SHA-256 values for every resolved wheel. A failed smoke test is written as a failed probe, not represented as a frozen passing lock.

The benchmark machine must already have an Ubuntu Python 3.11.* interpreter and venv support. The script does not add PPAs, modify APT sources, or install system packages. This avoids making an unreviewed system package-source change on the dedicated host.

## 4. Fixed Test input and leakage prevention

The prediction runner reads datasets/manifest.json to obtain the 200 IDs in baseline_membership.test, and opens only datasets/images/<id>.jpg. It never opens or passes datasets/labels.csv to an engine or worker. The evaluator is a separate program and is the only P4.2 executable that reads labels.csv.

The first hot round is the formal accuracy result. Its 200 predictions are written to predictions.csv and hashed before evaluation. The evaluator verifies this hash against sha256-manifest.json before reading labels. Later rounds cannot replace the first-round predictions or select a better accuracy result.

## 5. Deterministic execution plan

benchmark.plan uses Python's random.Random(seed) and generates the complete plan before any inference. The default seed is 20261201. It records ten cold-start blocks, randomized engine order, the same first Test image (manifest order) in every cold block, one common 200-image warmup order, and five hot rounds. Every hot round has one image order shared by all three engines and a randomized engine order. The JSON plan is hashed with SHA-256 and stored before execution.

## 6. Process lifecycle and timing boundaries

- Cold start: ten independent processes per engine. Parent perf_counter_ns() begins immediately before process creation and stops when the worker emits READY after imports and model initialization. The first inference after READY is timed separately. Cold-start order is randomized in ten blocks.
- Hot phase: one fresh process per engine is initialized and kept alive for the full hot phase. Each engine processes one full 200-image warmup round. Five measured rounds follow in randomized engine order. Every image has one latency per round.
- Worker prediction messages are streamed one image at a time to the parent. If a process exits mid-batch, already received records remain on disk, the run is marked failed, and the runner does not restart or resume the incomplete run.
- Image bytes are read before timing; decoding, preprocessing and inference are timed, but disk reads, normalization and result serialization are not. Only string outputs are accepted, stripped at the edges and checked against four ASCII digits. Per-image inference exceptions or invalid results count as errors; input read failures invalidate the run.

## 7. CPU, temperature and memory monitoring

The formal runner requires root privileges only to temporarily disable Turbo via intel_pstate/no_turbo=1 and set every CPU frequency policy to performance. It snapshots the original Turbo state, governors and frequency bounds before any mutation and verifies restoration in finally. It refuses to start if CPU 0-3 are unavailable, the performance governor is unavailable, or the environment cannot meet a 120-second temperature observation window (maximum 80 C; span recorded only) and a 60-second CPU idle window (CPU 2 at most 5%, CPU 0 at most 10%; CPU 1/3 recorded only) within 600 seconds after switching governors. CPU 2 is never offlined or disabled.

The lightweight controller is pinned to CPU 3, OCR workers to CPU 0, and the independent monitor to CPU 1. CPU 1 and CPU 3 are the benchmark support physical core. Existing host services may remain; this is a shared-services physical host, not an exclusively isolated laboratory. CPU 2 is the SMT sibling of CPU 0. A guard samples once per second across cold starts, warmup and hot rounds, using the preflight history for rolling 60-second CPU 2 windows. Any rolling mean above 5%, package temperature above 80 C, CPU configuration change or throttle-counter change invalidates the run. The independent hot-batch monitor retains RSS, per-CPU load, temperature and frequency summaries; short batch means do not substitute for the rolling window. No raw sample series is archived. The guard's detection is sampled, not instantaneous; failures are surfaced at phase or record boundaries. CPU topology and actual readings are retained in environment and memory summaries.

RSS is read from /proc/<pid>/status by a separate monitor process at 10ms intervals. Only initialization RSS, post-warmup RSS, five-round peak RSS, sample count and monitor CPU time are retained; the raw 10ms series is not archived. Temperature and frequency retain first/min/max/last summaries. Thermal-throttle counter deltas are reported; any counter increment during a measured batch invalidates the run. Turbo, CPU governors and original minimum/maximum frequency bounds are restored after the run and verified; restoration failures make the run invalid and are explicitly reported.

## 8. Accuracy analysis

- Each engine reports correct/200, accuracy and 95% Wilson confidence interval.
- tiny-CNN passes its accuracy gate at 180/200 or better. ddddOCR versions have no predeclared pass threshold; report their actual results.
- Three paired comparisons use exact McNemar tests: tiny-CNN vs each ddddOCR version, and ddddOCR 1.4.11 vs 1.6.1.
- Report accuracy difference in percentage points, discordant correctness counts, raw p-values and Holm-adjusted p-values. Family-wise error rate is 5%.
- Five rounds are not treated as 1,000 independent accuracy observations. Only round one is used for the formal accuracy comparison.

## 9. Performance and memory analysis

Report cold-start duration and first-inference duration separately. For hot inference, report Mean Latency as the primary metric, P50 and P95 as secondary metrics, and serial summed latency/Images per Second as supporting descriptive metrics.

Each engine/image has five paired latency measurements. Paired cluster Bootstrap resamples 200 images and keeps all five measurements for each selected image, with 10,000 iterations and 95% percentile intervals. Three pairwise Mean Latency comparisons use a centered two-sided image-cluster bootstrap null approximation with plus-one finite Monte Carlo correction and Holm correction at 5% family-wise error. Intervals are unadjusted percentile intervals conditional on the fixed images, host and rounds. P50/P95 intervals are reported as secondary evidence and do not override the Mean Latency conclusion.

RSS includes only the OCR worker process, including its Python, Pillow, ONNX Runtime and model memory. The parent process, monitor process and other processes are excluded. RSS may include file-backed resident pages; it is not total system memory. Units are MiB (1024² bytes).

## 10. Output and archival format

| File | Format | Purpose |
|---|---|---|
| execution-plan.json | JSON | seed and complete randomized execution plan |
| cold-start.csv | CSV | ten process cold starts and first inference per engine |
| run-events.jsonl | JSONL | process start/READY/shutdown, warmup, measured batches, CPU changes and failures |
| predictions.csv | CSV | first-round frozen per-image predictions, no labels |
| latency.csv | CSV | per-image latency for five rounds |
| environment.json | JSON | platform, governor, frequency, temperature, thermal counters and restoration evidence |
| memory.json | JSON | initialization, post-warmup and peak RSS summaries |
| environment-locks/*.json | JSON | resolved package versions, pip freeze, hashes for every resolved wheel and smoke evidence |
| statistics.json | JSON | accuracy, confidence intervals and paired statistical analysis |
| errors.csv | CSV | per-engine error samples, generated only by the evaluator |
| sha256-manifest.json | JSON | file sizes and SHA-256 values |
| report.md | Markdown | human-readable final results and limitations |

The run directory is under results/p4-benchmark/ so it is not excluded by the existing outputs/ ignore rule. Final verified run evidence is committed to Git. Virtual environments, wheel files, third-party model files and raw 10ms monitoring series are not committed.

## 11. Commands

From the repository root on the dedicated physical host:

    python3.11 tools/bootstrap_benchmark_envs.py
    python3.11 tools/benchmark_preflight.py
    sudo -E python3.11 tools/run_benchmark.py --environment-only
    sudo -E python3.11 tools/run_benchmark.py --validation-pilot
    python3.11 tools/evaluate_benchmark.py outputs/p4-benchmark/validation-pilot-<timestamp> --validation-pilot
    # Existing successful Pilot is reused; no new Pilot needed.
    python3.11 tools/final_benchmark_preflight.py --pilot-run <pilot-directory> --reference-zip <P4.1-reference.zip> --output-dir <new-preflight-directory>
    sudo -E python3.11 tools/run_isolated_benchmark.py --probe
    # Formal Test only after preflight evidence and independent review:
    sudo -E python3.11 tools/run_isolated_benchmark.py --run --final-preflight <new-preflight-directory>/final-preflight.json --env-root <new-preflight-directory>/envs
    python3.11 tools/evaluate_benchmark.py results/p4-benchmark/<run-directory>

The preflight is read-only. The formal runner requires sudo for governor changes and restores the prior governor values even on failure. The evaluator must only be run after a completed run and verifies the frozen predictions hash before opening labels.

## 12. Interpretation and limitations

This is a benchmark on one specified physical machine, not a general hardware ranking. The public Test set is fixed and public, not a confidential blind set. ddddOCR's original defaults are retained except for the disclosed ONNX Runtime thread cap. Do not infer broad production performance from this single host or dataset. Failed runs and partial evidence must be retained; a corrected run is a new complete run, never a silent continuation.

### Implementation validation note

The environment-only command temporarily sets governors and verifies the idle and temperature window without reading Test images or performing inference. It restores governors and controller affinity on exit. The failed run from 2026-12-01 must be retained; do not silently resume it. Existing smoke-passed environments can be reused for implementation checks; package reinstallation is not required solely for the pipe protocol fix.

### Approved environment amendment (2026-12-01)

The original 1% CPU2, CPU1/3 10% and 2 C temperature-span hard gates prevented execution on the shared-services host before Test results existed. User approved 5% CPU2 over 60 seconds, CPU0 preflight 10%, CPU1/3 and temperature span recorded only; 80 C ceiling, no throttling, affinity, performance governor and 600-second timeout unchanged. Do not stop networking/database services automatically. Validate with the deterministic first 20 Validation images, two cold blocks and five hot rounds (same runner/evaluator, explicitly marked validation_pilot, output under ignored outputs by default). No Test accuracy gate or formal claim applies to this pilot. Retain previous failed runs.

### Approved Turbo amendment (2026-12-01)

The previous Validation pilot reached 81 C in ddddOCR 1.6.1 round 4 (no throttle increment; sampled frequency up to 3.10 GHz). The approved uniform profile is performance + Turbo OFF for preflight, Validation pilot and formal Test. Keep the 80 C limit and all other gates unchanged. Save the original configuration in cpu-original.json before changes, set no_turbo=1, require every policy's maximum at or below the i5-3210M base frequency (2500000 kHz), and check the active configuration throughout. Do not write frequency limits unless restoration requires repair. Preserve original Turbo state even if already disabled. The protocol changes global host CPU settings temporarily; no BIOS or kernel boot changes. SIGKILL/power loss cannot be handled by finally; use cpu-original.json to inspect/recover settings if necessary. Do not compare the old Turbo-enabled pilot timing directly to the new profile. If the new pilot exceeds 80 C, investigate cooling rather than raising the threshold.

### Final Preflight (2026-12-01)

The no-Turbo Pilot completed all 300 hot predictions, six cold starts and evaluation; peak sampled temperature 75 C and maximum rolling CPU2 utilization 1.13%. Its evidence remains nonformal. Use the existing Python 3.11.11 interpreter (uv-managed on this host; no new interpreter installation) and the exact Pilot wheel hashes and resolved packages. Download only matching hashed wheels during preparation, preserve the original environments, rebuild new environments from verified local wheel files with no index or dependency resolution, compare exact freezes and run pip check. Verify loaded model bytes and actual ORT session options, and record installed environment logical bytes. The P4.1 validation reference ZIP SHA-256 is 633473ef6dee5ecbe7e88b4391a748256d734190fcece1ba3e27188836d8fa82; compare all 220 decoded outputs against its reference CSV and require 210/220 correct. No P4.1 logits are revalidated by this decoded-output check. No Test labels or images are used for this check. Formal execution requires a PASS receipt tied to Git revision, model, dataset and rebuilt environments; the runner rechecks the receipt and the actual loaded session identities. Launch via the private mount and network namespace wrapper: canonical labels.csv is bind-masked by /dev/null, only loopback network interface is present, and OCR workers run as the invoking non-root user. This isolates normal worker access, not adversarial privileged code. The wrapper audits tracked Git files before masking; the separate evaluator checks the recorded Git label blob after frozen evidence coverage validation. No global mount or network settings are changed. The formal worker launch includes taskset overhead (CPU0 affinity from interpreter startup); cold-start Pilot timing is not directly comparable to this implementation. Persistent workers must show at most 2% of one logical CPU each during a one-second idle check after warmup; this is an engineering sanity check, not a claim of continuous idle verification. Original and rebuilt wheel files, virtual environments and raw monitoring data are not committed. The evaluator reports Levenshtein-based character accuracy (clamped at zero), leading-zero exact accuracy, categories, per-round accuracy and frozen row coverage. These implementation changes require CI, physical-host preflight and independent review before formal Test.

### Local wheel installation verification

Compare installed distribution metadata (normalized package names and exact versions), not the origin-dependent serialization from pip freeze. Preserve strict exact pins in the original Pilot lock. Install using --no-index, --find-links and --require-hashes from the verified wheelhouse. A previous attempt's complete wheel sets may be copied with --reuse-wheelhouse after rechecking every filename, size and hash; no previous environment or receipt is overwritten.

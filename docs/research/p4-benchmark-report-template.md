# P4.2 Three-Engine Benchmark Report

**Status: NOT RUN — template only.** No measured values may be entered until a complete physical-host run is available.

## Environment

- Host: Ubuntu 24.04 x86_64 physical machine
- CPU: Intel Core i5-3210M, 2 cores / 4 threads (confirm on run host)
- Python: Ubuntu Python 3.11.* (record exact patch version)
- Environment lock records: environment-locks/*.json
- Execution plan SHA-256: pending

## Accuracy

| Engine | Correct / 200 | Accuracy | 95% Wilson CI | Gate |
|---|---:|---:|---:|---|
| tiny-CNN | Not run | Not run | Not run | ≥180/200 |
| ddddOCR 1.4.11 | Not run | Not run | Not run | Report only |
| ddddOCR 1.6.1 | Not run | Not run | Not run | Report only |

## Performance

Report cold start and first inference separately. For hot inference, report Mean (primary), P50, P95, total serial latency and Images/Second. Include per-engine 95% cluster Bootstrap intervals and pairwise Mean Latency intervals/p-values with Holm correction.

## Memory and environment stability

Report initialization RSS, post-warmup RSS, five-round Peak RSS, CPU temperature/frequency ranges, CPU 2 utilization, thermal-throttle counter deltas, governor restoration and monitor overhead.

## Error analysis

Include all incorrect or invalid predictions, per-image disagreement counts and failed-run evidence. Do not omit unfavorable samples.

## Limitations

The fixed Test set is public. Results characterize this dataset and the specified physical host only. ddddOCR native defaults are retained except for the explicitly disclosed ONNX Runtime single-thread cap.

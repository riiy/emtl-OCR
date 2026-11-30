# P4.1 Inference Implementation and Acceptance

**Status: IN PROGRESS — formal Validation gate pending**  
**Implementation branch:** `feat/p4-inference-runtime`  
**Base:** `a3b3524b624fa6c5a4cfd20395589a63a8e81675` (main after PR #7)  
**P3 status:** `ACCEPTED WITH EXCEPTION` (unchanged)

## 1. Frozen source artifact

The external Ubuntu training archive and selected checkpoint were verified in the preceding source-audit change, merged as PR #7.

| Check | Expected | Verified |
|---|---:|---|
| Archive bytes | 2,278,858 | 2,278,858 |
| Archive file count | 45 | 45 |
| Archive SHA-256 | `258709e118f4f0932c6195af773fa99baa0832e198cfaae2b42c127ac2fddda7` | Match |
| Checkpoint bytes | 341,205 | 341,205 |
| Checkpoint SHA-256 | `fbf479448f20a6b862900639fd9bf90d84d9931f61ced880b56680e76b525516` | Match |

The current local exporter strictly loads the original checkpoint into the unchanged `TinyCaptchaCNN("C")` definition, confirms 83,736 parameters, and exports ten float32 tensors. This export was executed with PyTorch 2.10.0+cpu in the local Debian 13 environment. The formal P4 validation job is configured to run with the P3 lock on Ubuntu 24.04.

## 2. Exported model

| Property | Value |
|---|---|
| Model | C |
| Seed / best epoch | 20261128 / 58 |
| Parameters | 83,736 |
| Encoding | Raw little-endian float32 |
| `weights.bin` size | 334,944 bytes |
| `weights.bin` SHA-256 | `af16f7a9461be7eea58c60400a2fcc92476e15c67a6afb73d2a7f4b54dcbd642` |
| Source Checkpoint SHA-256 | `fbf479448f20a6b862900639fd9bf90d84d9931f61ced880b56680e76b525516` |
| Tensor descriptors | 10 |

The JSON sidecar stores the frozen source identity, model architecture, preprocessing definition, tensor shapes, offsets, byte counts, per-tensor hashes, and whole-file hash.

## 3. Implementation contents

- `inference/runtime.py`: Pillow preprocessing, weight validation/loading, pure-Python Conv2d/Linear/ReLU, and four-position decoding.
- `inference/__main__.py`: local image CLI.
- `tools/export_inference_weights.py`: PyTorch-side export with source checkpoint SHA-256 and strict state-dictionary checks.
- `tools/validate_inference.py`: Validation-only comparison against the P3 PyTorch model definition.
- `tests/test_inference_runtime.py`: runtime unit tests and dependency isolation test.
- `.github/workflows/p4-inference.yml`: Pillow-only runtime tests and formal Ubuntu/P3-lock Validation gate.

The runtime imports only Python standard-library modules and Pillow. PyTorch and NumPy are used only by the export/verification tooling and are not imported by `inference.runtime`.

## 4. Local checks completed

| Check | Result |
|---|---|
| Original Checkpoint size and SHA-256 | PASS |
| Checkpoint payload load (`weights_only=True`) | PASS |
| Strict load into Model C | PASS |
| Parameter count | PASS (83,736) |
| All source tensors float32 and finite | PASS |
| Exported raw binary size | PASS (334,944 bytes) |
| Exported binary SHA-256 | Recorded above |
| Runtime-only unit tests | PASS (8 tests) |
| Synthetic-image preprocessing equality | PASS (exact float32 equality) |
| Synthetic-image logit tolerance | PASS (20 generated images; max absolute difference 2.3841858e-05) |
| Synthetic-image decoded predictions | PASS (20/20) |

Local checks ran on Debian GNU/Linux 13, Python 3.13.5, PyTorch 2.10.0+cpu, and the installed Pillow. These are development checks, not the formal platform acceptance.

## 5. Formal acceptance gates

| Gate | Requirement | Status |
|---|---|---|
| E01 | Frozen Checkpoint source identity | PASS |
| E02 | Exported weights are strict source-state export | PASS locally; CI verification pending |
| E03 | Preprocessing exact match on all 220 Validation images | PENDING |
| E04 | Logits `atol=1e-4`, `rtol=1e-5` on all Validation images | PENDING |
| E05 | Exact prediction agreement on 220/220 | PENDING |
| E06 | Validation accuracy 210/220 (95.455%) | PENDING |
| E07 | Four-digit decode and leading-zero preservation | PASS in unit tests |
| E08 | Runtime imports only standard library + Pillow | PASS in isolated local test |
| E09 | Corrupt/mismatched weight metadata rejected | PASS in unit tests |
| E10 | Existing regression tests and formal CI | PENDING |
| E11 | Test split not evaluated | PASS; no Test predictions or metrics produced |

The formal Validation script opens only the 220 records whose manifest split is `validation`. It does not open Test images or use Test labels. It writes per-image Validation predictions and a machine-readable summary to `outputs/p4-validation/`.

## 6. Formal environment and CI

The dedicated workflow runs:
- Runtime unit tests in a Python 3.12 environment with Pillow 13.0.0 and no PyTorch/NumPy installation.
- Validation equivalence on `ubuntu-24.04` using a dedicated environment that pins the P3 locked Python 3.12.16, PyTorch 2.14.1 CPU Generic, NumPy 2.3.3, and Pillow 13.0.0 versions, verifying PyTorch 2.14.1 CPU and Pillow 13.0.0 before running the 220-image gate.

Actual CI results will be recorded after the workflow completes. A workflow configuration or local synthetic test is not a substitute for a passing formal Validation run.

## 7. Scope and limitations

- No retraining, quantization, architecture change, or weight adjustment.
- No Test-split prediction, evaluation, or tuning.
- P3's cross-platform threshold and `ACCEPTED WITH EXCEPTION` status are unchanged.
- No ddddOCR environment or Benchmark work is included.
- P4.2 is not authorized by this change.
- The runtime is for local, non-authentication numeric image research as described by the project maintainer.

## 8. Final disposition

P4.1 remains **IN PROGRESS / NOT ACCEPTED** until E03–E06 and E10 pass in the formal Ubuntu 24.04 CI environment and the PR receives independent review. Do not merge this implementation PR as accepted before those gates are complete.

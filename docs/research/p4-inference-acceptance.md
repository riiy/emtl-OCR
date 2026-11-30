# P4.1 Inference Implementation and Acceptance

**Status: COMPLETED — independently reviewed and merged in PR #8**  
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
| E02 | Exported weights are strict source-state export | PASS; local source byte audit + formal PyTorch 2.14.1 strict reconstruction |
| E03 | Preprocessing exact match on all 220 Validation images | PASS (220/220) |
| E04 | Logits `atol=1e-4`, `rtol=1e-5` on all Validation images | PASS (8,800 logits) |
| E05 | Exact prediction agreement on 220/220 | PASS (220/220) |
| E06 | Validation accuracy 210/220 (95.455%) | PASS (210/220) |
| E07 | Four-digit decode and leading-zero preservation | PASS in unit tests |
| E08 | Runtime imports only standard library + Pillow | PASS in isolated local test |
| E09 | Corrupt/mismatched weight metadata rejected | PASS in unit tests |
| E10 | Existing regression tests and formal CI | PASS (P4 workflow + existing repository CI) |
| E11 | Test split not evaluated | PASS; no Test predictions or metrics produced |

The formal Validation script opens only the 220 records whose manifest split is `validation`. It does not open Test images or use Test labels. It writes per-image Validation predictions and a machine-readable summary to `outputs/p4-validation/`.

## 6. Formal environment and CI

The dedicated workflow completed successfully:

- [P4 Inference workflow run](https://github.com/riiy/emtl-OCR/actions/runs/46392821461): both jobs PASS.
- Runtime-only job: Python 3.12.16 with Pillow 13.0.0 only; 8/8 unit tests pass, CLI help passes, and the import-boundary check confirms no PyTorch/NumPy modules are loaded.
- Validation job: Ubuntu 24.04 x86_64, Python 3.12.16, PyTorch 2.14.1 CPU Generic, NumPy 2.3.3, Pillow 13.0.0.
- [Existing repository CI run](https://github.com/riiy/emtl-OCR/actions/runs/46391910601): PASS, including unit tests on Python 3.10/3.13, dataset audit, and P3 smoke jobs on Ubuntu 24.04 and Intel macOS.

Formal Validation results:

| Metric | Result |
|---|---:|
| Validation images | 220 |
| Exact preprocessing matches | 220/220 |
| Logits compared | 8,800 |
| Maximum absolute logit difference | 1.1444091796875e-05 |
| Maximum difference / allowed tolerance | 0.0903246582 |
| Logit tolerance | PASS (atol=1e-4, rtol=1e-5) |
| Exact decoded prediction agreement | 220/220 |
| Reference / pure-Python accuracy | 210/220 (95.455%) |
| Validation labels beginning with zero | 18 |
| Correct leading-zero samples | 16 |
| Test split accessed | No |

The machine-readable summary and per-image Validation CSV are retained as [workflow artifact 15363702861](https://github.com/riiy/emtl-OCR/actions/runs/46392821461/artifacts/15363702861). Artifact ZIP SHA-256: 633473ef6dee5ecbe7e88b4391a748256d734190fcece1ba3e27188836d8fa82.

The formal script loaded the exported tensors strictly into the unchanged P3 Model C definition, compared all 8,800 logits against the pure-Python implementation, and used only the Validation split. No Test image was opened, and no Test label or metric was used.

## 7. Scope and limitations

- No retraining, quantization, architecture change, or weight adjustment.
- No Test-split prediction, evaluation, or tuning.
- P3's cross-platform threshold and `ACCEPTED WITH EXCEPTION` status are unchanged.
- No ddddOCR environment or Benchmark work is included.
- P4.2 is not authorized by this change.
- The runtime is for local, non-authentication numeric image research as described by the project maintainer.

## 8. Merge and post-merge verification

- Pull request: [PR #8](https://github.com/riiy/emtl-OCR/pull/8)
- Independent Review: completed, as confirmed by the project maintainer before merge. The GitHub review API currently exposes no submitted review record for this PR; this close-out does not invent review comments or an approval event.
- Merged at: 2026-11-30T10:31:12Z
- Merge commit: `009eed057bc9282ddb52214a421214899b7f1ce5`
- `main` points to the merge commit.
- [Post-merge P4 workflow](https://github.com/riiy/emtl-OCR/actions/runs/46400768793): both Pillow-only runtime tests and Ubuntu 24.04 / P3-lock Validation equivalence jobs passed.
- [Post-merge repository Tests workflow](https://github.com/riiy/emtl-OCR/actions/runs/46400768836): dataset audit, Python 3.10/3.13 unit tests, P3 environment lock, and Ubuntu/macOS P3 smoke jobs all passed.
- Post-merge Validation artifact: [15369738509](https://github.com/riiy/emtl-OCR/actions/runs/46400768793/artifacts/15369738509), SHA-256 `dbbb85865da9e34eb7afcc1c53b7c0c1a600d075bbdacfc7180b726bddae8132`.

## 9. Final disposition

P4.1 is **COMPLETE**: implementation, frozen weight delivery, E01–E11 technical acceptance, independent Review (per maintainer confirmation), PR #8 merge, and post-merge CI are complete. P3 remains `ACCEPTED WITH EXCEPTION`; its thresholds and results are unchanged.

P4.2 has **not started**. No Test-split predictions or metrics were generated as part of P4.1. P4.2 requires a separate requirements interview, an approved final plan, and explicit implementation authorization.

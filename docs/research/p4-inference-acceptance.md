# P4.1 checkpoint source audit

**Status: PARTIAL EVIDENCE / NOT ACCEPTED**  
**Audit date:** 2026-11-30  
**Source baseline:** `03f6e33206f8f7b434130d67cb9176ccb32029fd` (main)

This record supplements the [P3 final acceptance report](p3-final-acceptance.md) and [artifact manifest](p3-artifact-manifest.json). It does not close P4.1 or revise P3's ACCEPTED WITH EXCEPTION disposition.

## Recovered source artifact

The original external Ubuntu training archive was supplied again. The archive was read locally; the selected regular file was read from the archive without extracting other members. Neither the archive nor its checkpoint binary is included in this change.

| Check | Expected | Observed | Result |
|---|---|---|---|
| Archive | p3-ubuntu-results.tar.gz | p3-ubuntu-results.tar.gz | PASS |
| Archive bytes | 2,278,858 | 2,278,858 | PASS |
| Archive regular files | 45 | 45 | PASS |
| Archive SHA-256 | 258709e118f4f0932c6195af773fa99baa0832e198cfaae2b42c127ac2fddda7 | Same | PASS |
| Member | ubuntu-x86_64/model-c/seed-20261128/best.pt | Same | PASS |
| Checkpoint bytes | 341,205 | 341,205 | PASS |
| Checkpoint SHA-256 | fbf479448f20a6b862900639fd9bf90d84d9931f61ced880b56680e76b525516 | Same | PASS |

## Local payload inspection

After checking the checkpoint digest, the audit used `torch.load` with `map_location="cpu"` and `weights_only=True`. No model forward pass or image prediction was performed.

Observed execution environment: Debian GNU/Linux 13, Linux x86_64, Python 3.13.5, PyTorch 2.10.0+cpu. This is **not** the approved Ubuntu 24.04 / P3 locked reference environment.

| Payload check | Observed |
|---|---|
| Format | emtl-ocr-p3-checkpoint-v1 |
| Model | C |
| Seed | 20261128 |
| Epoch | 58 |
| Recorded validation accuracy | 0.9545454545454546 |
| Recorded validation loss | 0.05017533979632638 |
| State dictionary tensor count | 10 |
| Total tensor elements | 83,736 |
| Tensor dtype | torch.float32 (all) |
| Finite values | True (all) |

The accuracy and loss in this table are **stored metadata**, not newly measured results. Payload inspection does not establish strict loading into the reference model, numerical equivalence, or runtime correctness.

## Outstanding acceptance gates

| Gate | Status |
|---|---|
| E01 Source checkpoint identity | PASS (local hash evidence) |
| E02 Exported weight consistency | NOT RUN |
| E03 Preprocessing equivalence | NOT RUN |
| E04 Logit equivalence | NOT RUN |
| E05 220/220 validation prediction agreement | NOT RUN |
| E06 Reproduced validation accuracy of 210/220 | NOT RUN |
| E07 Leading-zero preservation | NOT RUN |
| E08 Isolated runtime dependencies | NOT RUN |
| E09 Corrupt-weight handling | NOT RUN |
| E10 Existing regression tests | NOT RUN in local audit |
| E11 Test prediction isolation | No Test predictions or metrics produced by this audit |

P4.1 remains incomplete. The approved formal environment and all outstanding gates remain required. P4.2 is not authorized. No Test images or labels were inspected by this audit. No remote collection, authentication, login integration, or inference implementation is included.

## Local execution limitation

The local audit environment cannot resolve github.com, so it could not clone the repository or run its existing test suite. GitHub repository access and document changes use the connected GitHub service instead. Any remote CI results must be reviewed separately.

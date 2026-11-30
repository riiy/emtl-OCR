# P3 Final Acceptance Report

**Status: ACCEPTED WITH EXCEPTION**  
**Decision:** Scheme A approved on 2026-11-30.  
**Source baseline:** c7cf96db80c0b297bc4c7f60abfbdd2f0f3fb3b3 (main).

## 1. Executive decision

All 18 formal CPU training runs are complete: A/B/C × three seeds × Ubuntu x86_64 and Intel macOS x86_64. All 18 runs are marked completed. The required five artifacts exist for every run; checkpoint hashes match their summaries; checkpoint payload metadata and the checkpoint-selection rule were independently verified.

The original cross-platform acceptance criterion is **not met**: only 4 of 9 paired model/seed validation-accuracy comparisons are within the pre-approved 1.0 percentage-point threshold. The five failures are retained without changing the threshold. Under the approved Scheme A, P3 closes as **ACCEPTED WITH EXCEPTION**.

The formal frozen candidate is Ubuntu x86_64 / Model C / Seed 20261128. No Test-split predictions or metrics were produced or used for P3 model selection.

## 2. Protocol and execution audit

The runs follow [the P3 training protocol](p3-training-protocol.md) and [the fixed training config](../../configs/p3-training.json):

- Train 880 images; Validation 220 images; Test 200 images.
- Models A/B/C; seeds 20261127, 20261128, 20261129.
- Maximum 100 epochs; early stopping after 15 epochs without validation whole-image accuracy improvement.
- Batch size 64; AdamW, learning rate 0.001, weight decay 0.0001.
- CPU only; one intra-op and inter-op thread; deterministic algorithms enabled.
- Locked Python 3.12.16, PyTorch 2.14.1 CPU Generic, NumPy 2.3.3, Pillow 13.0.0.

| Platform | Expected runs | Completed | Failed | Files checked |
|---|---:|---:|---:|---:|
| Ubuntu x86_64 | 9 | 9 | 0 | 45 |
| Intel macOS x86_64 | 9 | 9 | 0 | 45 |
| **Total** | **18** | **18** | **0** | **90** |

For all 18 runs, verification passed for run status, platform/model/seed identity, parameter count, metrics row count, best-epoch bounds, checkpoint existence, checkpoint SHA-256, checkpoint payload metadata, and the highest-validation-accuracy / lower-loss tie-break rule. The embedded experiment config was identical for each paired run across platforms.

The repository audit command returns exit code 1 for this evidence set because it intentionally fails when the cross-platform threshold is not met. That is the recorded acceptance exception, not a run-artifact integrity failure.

## 3. Model selection

Mean and sample standard deviation are calculated across the three seed-level best-checkpoint validation accuracies.

| Platform | Model A | Model B | Model C | Highest mean | Selected |
|---|---:|---:|---:|---|---|
| Ubuntu x86_64 | 94.697% ± 1.312 pp | 91.364% ± 2.405 pp | 95.152% ± 0.946 pp | C | **C** |
| Intel macOS x86_64 | 95.303% ± 0.946 pp | 92.576% ± 0.694 pp | 94.697% ± 0.694 pp | A | **C** |

The approved rule selects the highest-mean architecture, then considers architectures within 1.0 percentage point of that mean and chooses the one with fewer parameters. Model C is eligible on both platforms and has 83,736 parameters, 152 fewer than Model A. Model B is outside the eligible range.

After architecture selection, the final Checkpoint is the median of the three seed-level best validation accuracies; validation loss breaks an accuracy tie.

| Platform | Selected model | Median seed | Median accuracy | Best epoch | Checkpoint SHA-256 |
|---|---|---:|---:|---:|---|
| Ubuntu x86_64 | C | 20261128 | 95.455% (210/220) | 58 | fbf479448f20a6b862900639fd9bf90d84d9931f61ced880b56680e76b525516 |
| Intel macOS x86_64 | C | 20261129 | 94.545% (208/220) | 61 | 1eae47e7ed803b9d5fffa0663271537aadc6b994e8ddd1206534624b6a5ac3fd |

## 4. Cross-platform acceptance result

The threshold is an absolute paired validation whole-image accuracy difference of no more than 1.0 percentage point.

| Model | Seed | Ubuntu | Intel Mac | Difference | Result |
|---|---:|---:|---:|---:|---|
| A | 20261127 | 93.182% | 96.364% | 3.182 pp | **FAIL** |
| A | 20261128 | 95.455% | 94.545% | 0.909 pp | PASS |
| A | 20261129 | 95.455% | 95.000% | 0.455 pp | PASS |
| B | 20261127 | 92.273% | 92.727% | 0.455 pp | PASS |
| B | 20261128 | 93.182% | 93.182% | 0.000 pp | PASS |
| B | 20261129 | 88.636% | 91.818% | 3.182 pp | **FAIL** |
| C | 20261127 | 94.091% | 95.455% | 1.364 pp | **FAIL** |
| C | 20261128 | 95.455% | 94.091% | 1.364 pp | **FAIL** |
| C | 20261129 | 95.909% | 94.545% | 1.364 pp | **FAIL** |

**Result: 4/9 PASS, 5/9 FAIL.** The threshold has not been relaxed. The Validation split contains 220 images, so one image changes whole-image accuracy by approximately 0.455 percentage point. Each Model C pair differs by three validation images.

## 5. Controlled numerical replay

A one-batch replay used one immutable reference bundle (SHA-256: d33c49ef760f56c4e7162e879f97cc3e2d010ef18cff41835632685189f8c9fa). Both platforms loaded the same 64 image tensors, labels, and Model A initial weights.

| Comparison | MKLDNN | Logits differing (of 2,560) | Gradients differing (of 83,888) | Updated parameters differing (of 83,888) | Loss |
|---|---|---:|---:|---:|---|
| Mac AVX2 vs Ubuntu DEFAULT | Enabled | 1,598 | 39,176 | 2,981 | Bitwise equal |
| Mac DEFAULT vs Ubuntu DEFAULT | Enabled | 1,598 | 39,080 | 2,932 | Bitwise equal |
| Mac DEFAULT vs Ubuntu DEFAULT | Disabled | 1,479 | 38,426 | 2,820 | Bitwise equal |

Maximum absolute differences for the three comparisons respectively:

- Logits: 1.49e-8, 1.49e-8, 1.86e-8.
- Gradients: 7.45e-9, 6.05e-9, 1.86e-9.
- Updated parameters: 5.14e-7, 5.14e-7, 8.52e-7.

The controlled replay confirms non-bitwise-identical CPU results even with identical inputs and initial weights. Forcing DEFAULT dispatch and disabling MKLDNN do not remove the differences. It does not identify one exclusive root cause or quantify how much CPU arithmetic contributed to the full-training accuracy gaps.

Other recorded diagnostics show identical training-source, epoch-order, dataset Manifest, labels, and preprocessing hashes. However, direct-augmentation aggregate hashes and same-seed initial model-weight hashes differed across platform builds. The augmentation discrepancy remains unresolved. The controlled replay bypasses initialization differences by loading one shared initial state.

## 6. Frozen formal Checkpoint

| Property | Frozen value |
|---|---|
| Platform / model / seed | Ubuntu x86_64 / C / 20261128 |
| Path | outputs/p3/ubuntu-x86_64/model-c/seed-20261128/best.pt |
| Parameters | 83,736 |
| Best epoch / epochs completed | 58 / 73 |
| Validation accuracy | 95.455% (210/220) |
| Validation loss | 0.05017533979632638 |
| File size | 341,205 bytes |
| SHA-256 | fbf479448f20a6b862900639fd9bf90d84d9931f61ced880b56680e76b525516 |

The Checkpoint binary is not committed. The P3 protocol and .gitignore keep outputs/ outside the repository; the binary remains in the original training artifact store. The manifest freezes its path, size, and SHA-256 for verification before use.

## 7. Evidence archive inventory

| Artifact | Files | Bytes | SHA-256 |
|---|---:|---:|---|
| p3-ubuntu-results.tar.gz | 45 | 2,278,858 | 258709e118f4f0932c6195af773fa99baa0832e198cfaae2b42c127ac2fddda7 |
| p3-macos-results.tar.gz | 45 | 2,278,858 | 53ade391962900d34fb26f9a430169eec6f2eb545f6937064cae1f3c5b773ba1 |
| p3-replay.tar.gz | 9 | 6,019,693 | 3e9254757a80f286eee30b8edb5b61ea5b0490ef8909a64c6e37e1cdb1261243 |
| p3-replay-no-mkldnn.tar.gz | 6 | 4,305,839 | aab8b8e6e62f678a88d1654073b10e5e2d944250bedefd651371680d1e5cb3f2 |
| conda-lock.yml | — | 121,693 | 82740579cb373c1cdc5769ce201bc2a477b1c4bf761445b3d0a4aecead92a49a |

The [machine-readable artifact manifest](p3-artifact-manifest.json) records all 18 runs, Checkpoint identities, per-platform summaries, paired comparisons, source/data hashes, archive hashes, and numerical replay diagnostics. Archives and Checkpoint binaries remain outside Git; their hashes are recorded here.

## 8. Limitations and P4 handoff

- The original paired cross-platform accuracy requirement failed in 5 of 9 pairs.
- Initialization and direct-augmentation diagnostics were not bitwise identical across platforms.
- The controlled replay showed small floating-point differences but did not establish one exclusive cause for the full-training accuracy gaps.
- The frozen Checkpoint binary remains external; only its identity is committed.
- The Test split was not evaluated. No P3 Test score exists.

P4 may use the frozen Ubuntu Model C Checkpoint after verifying its SHA-256. The fixed Test split is reserved for the pre-declared final offline evaluation and must not be used for further model selection or tuning.

## 9. Final status

| Item | Status |
|---|---|
| Training runs | PASS (18/18) |
| Run artifact integrity | PASS (18/18) |
| Checkpoint selection audit | PASS (18/18) |
| Protocol/model selection | PASS |
| Cross-platform paired accuracy | **FAIL (4/9 within threshold)** |
| Formal Checkpoint identity | FROZEN |
| Test split evaluated | NO |
| **Overall P3** | **ACCEPTED WITH EXCEPTION** |

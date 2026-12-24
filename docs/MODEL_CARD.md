# Model card: NeuroScan

**Task.** Normal or tumor, for one brain MRI slice or one breast ultrasound image.
**Model.** EfficientNet-B0, about 4.0M parameters, one grayscale channel, 224 x 224 input. Started from ImageNet weights. A second EfficientNet-B0 with a small decoder (4.2M parameters) outlines the tumor.
**First training.** BRISC 2025 (brain: glioma, meningioma, pituitary, no tumor) and BUSI (breast: benign, malignant, normal). 2,880 tumor and 968 normal scans, each also used with the tumor or a healthy patch covered. Scans that nearly repeat a test scan were left out.
**Second training.** The same scans plus 2,508 from other places: TCGA-LGG (58 brain tumor patients, 2 hospitals), IXI (75 healthy adults) and BUS-BRA (376 breast patients, 2 scanners).
**Tests.** 1,157 scans from the first two collections. 1,736 scans of 592 patients from 3 hospitals and 2 scanners that were never used in training. 862 scans of 171 new patients from the places used in training.

## Use

For learning and demonstration. **Not** for diagnosis, triage or any decision about a patient.

## Test results

| Scans | Count | Accuracy (95% interval) | Tumors found | Normals cleared | Always "tumor" |
| --- | --- | --- | --- | --- | --- |
| Both | 1,157 | 95.8% (94.5 to 96.8) | 95.6% | 97.0% | 85.6% |
| Brain | 1,000 | 96.3% (94.9 to 97.3) | 95.7% | 100% | 86.0% |
| Breast | 157 | 92.4% (87.1 to 95.6) | 94.6% | 81.5% | 82.8% |

The last column is the score for calling every scan a tumor, because most of these scans have one.

**Other hospitals.** Intervals resample whole patients.

| | New hospital or scanner: before | After (95% interval) | New patient, known place: before | After (95% interval) |
| --- | --- | --- | --- | --- |
| Brain, contrast: tumors found | 20% | 59% (46 to 71) | 30% | 67% (53 to 80) |
| Brain, contrast: slices without tumor cleared | 92% | 92% (87 to 96) | 92% | 97% (94 to 100) |
| Brain, FLAIR: tumors found | 34% | 88% (81 to 94) | 38% | 85% (76 to 94) |
| Brain, FLAIR: slices without tumor cleared | 93% | 94% (91 to 97) | 88% | 99% (97 to 100) |
| Healthy brains (IXI) cleared | not tested | not tested | 100% | 100% |
| Breast, benign lesions found | 27% | 88% (85 to 91) | 62% | 97% (95 to 99) |
| Breast, cancers found | 36% | 91% (88 to 95) | 70% | 100% (81 scans) |
| Breast, lesion covered, still "tumor" | 6% | 32% (28 to 35) | 20% | 55% (47 to 63) |
| ROC AUC, brain contrast / FLAIR | 0.56 / 0.63 | 0.88 / 0.97 | 0.63 / 0.59 | 0.91 / 0.99 |
| Outline Dice, brain contrast / FLAIR | 0.22 / 0.39 | 0.52 / 0.78 | 0.28 / 0.46 | 0.55 / 0.78 |
| Outline Dice, breast benign / cancer | 0.55 / 0.55 | 0.81 / 0.80 | 0.70 / 0.65 | 0.89 / 0.84 |

**Share still called "tumor" after covering the tumor,** on the original test. Training used the first four ways of covering. "Shift" was kept for testing.

| Covered by | Brain: first model | Second | This one | Breast: first model | Second | This one |
| --- | --- | --- | --- | --- | --- | --- |
| Inpainting (Telea) | 93.9% | 1.8% | 1.1% | 93.6% | 1.0% | 0.9% |
| Inpainting (Navier-Stokes) | 93.3% | 1.5% | 1.3% | 95.5% | 0.0% | 0.9% |
| Mirrored tissue | 89.4% | 17.3% | 9.8% | 77.3% | 22.7% | 26.1% |
| Tissue from a normal scan | 93.9% | 5.8% | 5.1% | 73.6% | 12.5% | 20.7% |
| **Shifted tissue (never trained on)** | **94.5%** | **22.3%** | **10.9%** | **70.3%** | **18.1%** | **17.3%** |

Covering a healthy patch the same way leaves the answer at "tumor" for 97 to 100% of scans with the shift method.

**Second opinion from the outline network.** A scan goes to review when confidence is below 90% or the two networks disagree.

| | Brain, 90% rule only | Brain, with second opinion | Breast, 90% rule only | Breast, with second opinion |
| --- | --- | --- | --- | --- |
| Scans answered | 86.4% | 85.9% | 59.9% | 59.2% |
| Right when answered | 98.6% | 99.0% | 97.9% | 98.9% |
| Tumors called normal | 12 | 9 | 1 | 0 |
| Healthy scans sent to review | 8 of 140 | 10 of 140 | 23 of 27 | 23 of 27 |
| Tumor covered, still confidently "tumor" | 2.3% | 2.3% | 6.7% | 6.7% |

Outlines, on every test tumor: mean Dice 0.82 for brain and 0.77 for breast.

## Known problems

1. **It misses tumors:** 44 of 990 on the original test, and 41% on contrast MRI from a new hospital. After the review rule, 9% of the tumor scans there are still confidently called normal.
2. **False alarms on breast scans from other scanners are unknown.** BUS-BRA has no healthy scans.
3. **It has partly learned "this scanner means lesion".** That is the 55% in the "lesion covered" row. Covered copies in training were meant to prevent it and did so only in part.
4. **Few healthy breast scans.** It clears 22 of 27, and the interval is 63 to 92%.
5. **Heatmaps are not outlines.** The hottest pixel is inside the tumor for 56% of brain scans and 82% of breast scans. Always picking the image centre would give 13% and 26%.
6. **No patient IDs in BRISC and BUSI.** Different scans of one patient may be in both training and the original test.
7. **The guard is not proven on other medical images.** It refused 487 of 500 photos and 79 of 100 drawn patterns.

Every number is in [reports/evaluation.json](../reports/evaluation.json), [reports/external.json](../reports/external.json), [reports/external_before.json](../reports/external_before.json) or [reports/counterfactual.json](../reports/counterfactual.json). The first model's report is [reports/evaluation_original.json](../reports/evaluation_original.json).

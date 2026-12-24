# Model card: NeuroScan

**Task.** Normal or tumor, for one brain MRI slice or one breast ultrasound image.
**Model.** EfficientNet-B0, about 4.0M parameters, one grayscale channel, 224 x 224 input. Started from ImageNet weights. A second EfficientNet-B0 with a small decoder (4.2M parameters) outlines the tumor.
**Data.** BRISC 2025 (brain: glioma, meningioma, pituitary, no tumor) and BUSI (breast: benign, malignant, normal). Trained on 2,880 tumor and 968 normal scans, each also used with the tumor or a healthy patch covered. Tested on 1,157 scans. Training scans that nearly repeat a test scan were left out.

## Use

For learning and demonstration. **Not** for diagnosis, triage or any decision about a patient.

## Test results

| Scans | Count | Accuracy (95% interval) | Tumors found | Normals cleared | Always "tumor" |
| --- | --- | --- | --- | --- | --- |
| Both | 1,157 | 95.5% (94.2 to 96.6) | 94.8% | 99.4% | 85.6% |
| Brain | 1,000 | 96.4% (95.1 to 97.4) | 95.8% | 100% | 86.0% |
| Breast | 157 | 89.8% (84.1 to 93.6) | 88.5% | 96.3% | 82.8% |

The last column is the score for calling every scan a tumor, because most of these scans have one.

**Share still called "tumor" after covering the tumor.** Training used the first four ways of covering. "Shift" was kept for testing.

| Covered by | Brain, first model | Brain, this model | Breast, first model | Breast, this model |
| --- | --- | --- | --- | --- |
| Inpainting (Telea) | 93.9% | 1.8% | 93.6% | 1.0% |
| Inpainting (Navier-Stokes) | 93.3% | 1.5% | 95.5% | 0.0% |
| Mirrored tissue | 89.4% | 17.3% | 77.3% | 22.7% |
| Tissue from a normal scan | 93.9% | 5.8% | 73.6% | 12.5% |
| **Shifted tissue (never trained on)** | **94.5%** | **22.3%** | **70.3%** | **18.1%** |

Covering a healthy patch the same way leaves the answer at "tumor" for 96 to 100% of scans with the shift method.

**Second opinion from the outline network.** A scan goes to review when confidence is below 90% or the two networks disagree.

| | Brain, 90% rule only | Brain, with second opinion | Breast, 90% rule only | Breast, with second opinion |
| --- | --- | --- | --- | --- |
| Scans answered | 91.3% | 90.0% | 72.0% | 65.6% |
| Right when answered | 98.8% | 99.3% | 99.1% | 100% (103 scans) |
| Tumors called normal | 11 | 6 | 1 | 0 |
| Healthy scans sent to review | 2 of 140 | 3 of 140 | 12 of 27 | 21 of 27 |
| Tumor covered, still confidently "tumor" | 5.7% | 3.8% | 9.2% | 9.2% |

Outlines, on every test tumor: mean Dice 0.79 for brain and 0.76 for breast.

## Known problems

1. **It misses tumors:** the main network calls 51 of 990 normal (the first model: 14). Most of those are marked for review, and 6 are not.
2. **The outline network is too eager on breast scans.** It marks something in 20 of 27 healthy ones.
3. **It still uses other clues in some scans,** as the last row above shows.
4. **Heatmaps are not outlines.** The hottest pixel is inside the tumor for 55% of brain scans and 85% of breast scans. Always picking the image centre would give 12% and 28%.
5. **No patient IDs.** Different scans of one patient may be in both training and test.
6. **The guard is not proven on other medical images.** It refused 497 of 500 photos and 94 of 100 drawn patterns.
7. **No outside test.** All scans come from the same two datasets as the training scans.

Every number is in [reports/evaluation.json](../reports/evaluation.json) or [reports/counterfactual.json](../reports/counterfactual.json). The first model's report is [reports/evaluation_original.json](../reports/evaluation_original.json).

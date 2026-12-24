# NeuroScan AI

A web app that screens **brain MRI** and **breast ultrasound** images for tumors. My first model scored 98%, but it was not looking at the tumor. My second one was, but it failed at other hospitals. This is the third.

EfficientNet-B0 (PyTorch) behind a FastAPI service, with a React app. It returns a prediction, an outline of the suspected tumor from a second network, a Grad-CAM heatmap, and two kinds of "I don't know": one for unsure predictions and one for pictures that are not scans.

> Research demo, not a medical device. A doctor must confirm every result.

![Results page](docs/results-page.png)

## What I found

**1. The first model was right for the wrong reason.** It was right on 98.0% of 1,157 test scans. Then I painted the tumors out of those scans, and it still said "tumor" for 94% of the brain scans. It had learned some other clue in the dataset. So I trained a second model on pairs: the scan with its tumor, and the same scan with the tumor covered, labelled "normal".

**2. The second model failed at other hospitals.** I collected scans from places it had never seen. It found only 20 to 34% of the brain tumors there. So I trained it further with scans from more hospitals, and kept three hospitals and two ultrasound scanners out of training for the test.

| Hospitals and scanners never used in training | Scans (patients) | Second model | This model (95% interval) |
| --- | --- | --- | --- |
| Brain tumors found, contrast MRI | 138 (28) | 20% | **59%** (46 to 71) |
| Brain tumors found, FLAIR MRI | 151 (30) | 34% | **88%** (81 to 94) |
| Slices without tumor cleared, contrast | 237 (28) | 92% | 92% (87 to 96) |
| Slices without tumor cleared, FLAIR | 262 (30) | 93% | 94% (91 to 97) |
| Benign breast lesions found | 637 (387) | 27% | **88%** (85 to 91) |
| Breast cancers found | 311 (175) | 36% | **91%** (88 to 95) |

It still misses 4 in 10 tumors on contrast scans from a new hospital. Most of those misses are refused or marked for review, but 9% are not.

**3. The original tests still hold.** All three models, same 1,157 scans. Tumors are covered in a way that training never used.

| Test | First model | Second model | This model |
| --- | --- | --- | --- |
| Still says "tumor" with the tumor covered, brain | 94.5% | 22.3% | **10.9%** |
| Still says "tumor" with the tumor covered, breast | 70.3% | 18.1% | **17.3%** |
| Heatmap peak is inside the tumor, brain | 22.9% | 55.1% | **55.5%** |
| Accuracy, brain (1,000 scans) | **99.4%** | 96.4% | 96.3% |
| Accuracy, breast (157 scans) | 89.2% | 89.8% | **92.4%** |
| Healthy breast scans cleared (27) | 66.7% | **96.3%** | 81.5% |
| Tumors found, all scans | **98.6%** | 94.8% | 95.6% |

**A second opinion.** A second network draws the tumor's outline (Dice 0.82 brain, 0.77 breast, where 1 is a perfect match with the doctor's outline). If it marks something and the first network says "normal", or the other way round, the app marks the scan for review. This cuts tumors confidently called normal from 13 to 9 of 990.

**Two more checks**

- **Repeated scans.** 66% of test scans look almost the same as one the first model trained on. I removed all of those from later training. No patient from the new collections is on both sides, and I found no near copies between the old and new collections.
- **Pictures that are not scans.** A guard refuses 487 of 500 ordinary photos and accepts 98.6% of real scans.

## How it works

```
upload ─► read PNG / JPG / NIfTI ─► EfficientNet-B0 ─► guard: is this a scan? ─► no: refuse (422)
                                                              │ yes
      prediction, outline, heatmap ◄── 90% sure, and the ◄──┘
                                    outline network agrees?
                                      └─ no: marked "needs review"
```

- **Guard** ([src/guard.py](src/guard.py)). PCA on the network's features learns what real scans look like. Pictures far from that are refused. It also tells brain from breast.
- **Outline network** ([models/outliner.py](models/outliner.py)). An EfficientNet-B0 with a small decoder that merges coarse and fine feature maps. It learned from the same covered and uncovered scans. Where the tumor is covered, the right outline is empty.
- **Needs review.** Below 90% confidence, or when the two networks disagree, the app does not give a clear answer. It answers 86% of brain scans and 59% of breast scans, and is right on 99% of those.
- **Grad-CAM in one forward pass** ([src/cam.py](src/cam.py)). This network ends in average pooling and one linear layer, so the gradients are constants and no backward pass is needed. A test compares it with the reference library.
- **NIfTI volumes.** The app scores the middle 60% of slices and shows the most suspicious one. Taking the worst of many slices raises false alarms, and I have not measured by how much.

## Run it

```bash
docker build -t neuroscan . && docker run -p 5001:5001 neuroscan   # http://localhost:5001
```

Or without Docker (Python 3.11+, Node 22):

```bash
make install && make serve
python predict.py --image scan.png --heatmap heatmap.jpg --outline outline.jpg
```

| Endpoint | Purpose |
| --- | --- |
| `POST /predict` | Analyse a scan. 400 unreadable, 413 too large, 415 wrong type, 422 not a scan. |
| `GET /model-info` | Measured results. The web app reads its numbers from here. |
| `GET /ready`, `/health` | Checks for a load balancer |
| `GET /metrics` | Prometheus: outcomes, speed, and distance from the training scans (rises when inputs drift) |

File names are never logged, because they can contain patient names. Uploads are not kept.

## Reproduce the results

Download BRISC 2025 ([paper](https://arxiv.org/abs/2506.14318)) and BUSI ([paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC6906728/)) into `Datasets/`, then:

```bash
python scripts/merge_datasets.py && python scripts/check_leakage.py
python train.py                          # the first model
python scripts/train_counterfactual.py   # the second model; about 40 minutes on 4 CPU cores
python scripts/train_outliner.py         # the outline network; about 35 minutes
python scripts/prepare_external.py --lgg DIR --ixi DIR --busbra DIR      # the other hospitals
python scripts/train_multisite.py main && python scripts/train_multisite.py outline    # about 50 minutes
make evaluate                            # writes reports/
```

| Path | What it is |
| --- | --- |
| `api.py`, `src/inference.py` | Service, file reading and prediction |
| `src/` | Dataset, guard, Grad-CAM, tumor erasing |
| `train.py`, `evaluate.py`, `scripts/` | Training and every check in the tables above |
| `reports/` | Results as JSON |
| `frontend/` | React app |
| `tests/` | 44 tests: `make test` |

More: [interview guide](docs/INTERVIEW_GUIDE.md) and [model card](docs/MODEL_CARD.md).

## Limits

- One binary question, public data, no clinical testing.
- **Breast scans from another scanner: false alarms are unknown.** Every image in that collection shows a lesion, so there was no healthy scan to test on.
- **Part of the breast gain is a shortcut.** With the lesion covered, it still says "tumor" for 32% of scans from new scanners, and for 55% from the two scanners it trained on. For those two it has partly learned "this scanner means lesion".
- The new brain scans are all one tumor type, lower-grade glioma. The healthy brains come from one place (IXI, London) that is also in training.
- BRISC and BUSI have no patient IDs, so scans of one patient may sit in both training and the original test.
- More scans go to review than before: 14% of brain and 41% of breast scans, including 23 of 27 healthy breast scans.
- The guard is a little weaker than before, because "scan" now covers more kinds of picture. It lets through 13 of 500 photos (3 before) and 21 of 100 drawn patterns (6 before).

## Sources

BRISC 2025 and BUSI (above), [TCGA-LGG with outlines](https://huggingface.co/datasets/gymprathap/Brain-MRI-LGG-Segmentation) (originally by [Buda and others](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation)), [IXI](https://brain-development.org/ixi-dataset/) and [BUS-BRA](https://huggingface.co/datasets/UltraBench/BUS-BRA). No scans are included here except the example in the screenshot.

## License

The code is under the [MIT license](LICENSE). The trained models learned from the datasets above, which keep their own terms, so use the models for research and learning only.

## Credits

Built by [Hardik Chauhan](https://github.com/hardikchauhan21), with help from Claude (Anthropic).

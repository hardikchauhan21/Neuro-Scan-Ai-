# NeuroScan AI

A web app that screens **brain MRI** and **breast ultrasound** images for tumors. My first model scored 98%, but tests showed it was not looking at the tumor. This one was trained so that it has to.

EfficientNet-B0 (PyTorch) behind a FastAPI service, with a React app. It returns a prediction, an outline of the suspected tumor from a second network, a Grad-CAM heatmap, and two kinds of "I don't know": one for unsure predictions and one for pictures that are not scans.

> Research demo, not a medical device. A doctor must confirm every result.

![Results page](docs/results-page.png)

## What I found

The first model was right on **98.0%** of 1,157 test scans. Then I painted the tumors out of those scans, and it **still said "tumor" for 94% of the brain scans**. It had learned some other clue in the dataset. In a hospital, that clue would be gone.

So I trained a second model on pairs: the scan with its tumor, and the same scan with the tumor covered, labelled "normal". Both were tested on the same scans, with a way of covering tumors that the second model had never seen.

| Test | First model | This model |
| --- | --- | --- |
| Still says "tumor" with the tumor covered, brain | 94.5% | **22.3%** |
| Still says "tumor" with the tumor covered, breast | 70.3% | **18.1%** |
| Heatmap peak is inside the tumor, brain | 22.9% | **55.1%** |
| Healthy breast scans cleared | 66.7% | **96.3%** |
| Accuracy, brain (1,000 scans) | **99.4%** | 96.4% |
| Accuracy, breast (157 scans) | 89.2% | 89.8% |
| Tumors found, all scans | **98.6%** | 94.8% |

I gave up three points of accuracy on brain scans for a model that depends far more on the tumor. It is still not fixed: 22% is not zero, and it misses 51 of 990 tumors.

**A second opinion.** The heatmap only shows roughly where the model looked. So I trained a second network to draw the tumor's outline, using the outlines doctors drew. If it marks something and the first network says "normal", or the other way round, the app gives no clear answer and marks the scan for review.

| Test on 1,157 scans | Brain | Breast |
| --- | --- | --- |
| Overlap with the doctor's outline (Dice, 1 is perfect) | 0.79 | 0.76 |
| Outline touches the tumor | 95.0% | 97.7% |
| Tumors confidently called normal, before | 11 of 860 | 1 of 130 |
| Tumors confidently called normal, with the second opinion | **6 of 860** | **0 of 130** |
| Scans that get a clear answer, before and after | 91.3%, then 90.0% | 72.0%, then 65.6% |

The price is on breast scans. The second network marks something in 20 of 27 healthy ones, so 21 of them now go to review instead of 12. I also hoped it could replace the first network. It could not: by itself it finds only 88.5% of brain tumors.

Two more checks:

- **Repeated scans.** 66% of test scans look almost the same as one the first model trained on. I removed all of those from the second model's training data.
- **Pictures that are not scans.** Without a guard, the model calls 95% of ordinary photos "Normal". The guard refuses 497 of 500 photos and accepts 98.5% of real scans.

## How it works

```
upload ─► read PNG / JPG / NIfTI ─► EfficientNet-B0 ─► guard: is this a scan? ─► no: refuse (422)
                                                              │ yes
      prediction, outline, heatmap ◄── 90% sure, and the ◄──┘
                                    outline network agrees?
                                      └─ no: marked "needs review"
```

- **Guard** ([src/guard.py](src/guard.py)). PCA on the network's features learns what real scans look like. Pictures far from that are refused. It also tells brain from breast.
- **Outline network** ([models/outliner.py](models/outliner.py)). An EfficientNet-B0 with a small decoder that merges coarse and fine feature maps. It learned from the same covered and uncovered scans; where the tumor is covered, the right outline is empty.
- **Needs review.** Below 90% confidence, or when the two networks disagree, the app does not give a clear answer. Otherwise it is right on 99.3% of brain scans and on all 103 breast scans that it answers.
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
python scripts/train_counterfactual.py   # the main network; about 40 minutes on 4 CPU cores
python scripts/train_outliner.py         # the outline network; about 35 minutes
make evaluate                            # writes reports/evaluation.json
```

| Path | What it is |
| --- | --- |
| `api.py`, `src/inference.py` | Service, file reading and prediction |
| `src/` | Dataset, guard, Grad-CAM, tumor erasing |
| `train.py`, `evaluate.py`, `scripts/` | Training and every check in the table above |
| `reports/` | Results as JSON |
| `frontend/` | React app |
| `tests/` | 39 tests: `make test` |

More: [interview guide](docs/INTERVIEW_GUIDE.md) and [model card](docs/MODEL_CARD.md).

## Limits

- Two public datasets, one binary question. No clinical testing.
- No patient IDs, so scans of one patient may sit in both training and test. The near-copy check only catches images that look alike.
- Only 27 healthy breast scans in the test set, so the true share that is cleared could be anywhere from 82% to 99%.
- Covering a tumor leaves other signs, such as swelling. Some of the 22% may be fair answers.
- I compared three ways to combine the two networks on the test set and they came out close, so the 12 to 6 drop may be slightly flattering.
- The guard was tested on photos and drawn patterns, not on other medical images such as a chest X-ray. 6 of 100 drawn patterns got past it.

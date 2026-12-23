# NeuroScan AI

A web app that screens **brain MRI** and **breast ultrasound** images for tumors. My first model scored 98%, but tests showed it was not looking at the tumor. This one was trained so that it has to.

EfficientNet-B0 (PyTorch) behind a FastAPI service, with a React app. It returns a prediction, a Grad-CAM heatmap, and two kinds of "I don't know": one for unsure predictions and one for pictures that are not scans.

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

Two more checks:

- **Repeated scans.** 66% of test scans look almost the same as one the first model trained on. I removed all of those from the second model's training data.
- **Pictures that are not scans.** Without a guard, the model calls 95% of ordinary photos "Normal". The guard refuses 497 of 500 photos and accepts 98.5% of real scans.

## How it works

```
upload ─► read PNG / JPG / NIfTI ─► EfficientNet-B0 ─► guard: is this a scan? ─► no: refuse (422)
                                                              │ yes
      prediction, heatmap, scan type ◄── sure enough (90%)? ◄─┘
                                          └─ no: marked "needs review"
```

- **Guard** ([src/guard.py](src/guard.py)). PCA on the network's features learns what real scans look like. Pictures far from that are refused. It also tells brain from breast.
- **Needs review.** Below 90% confidence the app does not give a clear answer. Above it, it is right on 98.8% of brain scans (91% of them get an answer) and 99.1% of breast scans (72% get an answer).
- **Grad-CAM in one forward pass** ([src/cam.py](src/cam.py)). This network ends in average pooling and one linear layer, so the gradients are constants and no backward pass is needed. A test compares it with the reference library.
- **NIfTI volumes.** The app scores the middle 60% of slices and shows the most suspicious one. Taking the worst of many slices raises false alarms, and I have not measured by how much.

## Run it

```bash
docker build -t neuroscan . && docker run -p 5001:5001 neuroscan   # http://localhost:5001
```

Or without Docker (Python 3.11+, Node 22):

```bash
make install && make serve
python predict.py --image scan.png --heatmap heatmap.jpg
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
python scripts/train_counterfactual.py   # the model the app serves; about 40 minutes on 4 CPU cores
make evaluate                            # writes reports/evaluation.json
```

| Path | What it is |
| --- | --- |
| `api.py`, `src/inference.py` | Service, file reading and prediction |
| `src/` | Dataset, guard, Grad-CAM, tumor erasing |
| `train.py`, `evaluate.py`, `scripts/` | Training and every check in the table above |
| `reports/` | Results as JSON |
| `frontend/` | React app |
| `tests/` | 29 tests: `make test` |

More: [interview guide](docs/INTERVIEW_GUIDE.md) and [model card](docs/MODEL_CARD.md).

## Limits

- Two public datasets, one binary question. No clinical testing.
- No patient IDs, so scans of one patient may sit in both training and test. The near-copy check only catches images that look alike.
- Only 27 healthy breast scans in the test set, so the true share that is cleared could be anywhere from 82% to 99%.
- Covering a tumor leaves other signs, such as swelling. Some of the 22% may be fair answers.
- The guard was tested on photos and drawn patterns, not on other medical images such as a chest X-ray. 6 of 100 drawn patterns got past it.

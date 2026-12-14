# NeuroScan AI

A full-stack web app that screens **brain MRI** and **breast ultrasound** images for tumours. A PyTorch EfficientNet-B0 model is served by a FastAPI backend, and a React dashboard shows the prediction, class probabilities and a **Grad-CAM heatmap** of where the model looked.

> Screening aid only, not a diagnosis. A doctor must confirm every result.

## How it works

```
React (upload) ──► FastAPI POST /predict ──► validate file ──► preprocess (grayscale, 224x224)
                                                                     │
          JSON: label, probabilities, Grad-CAM, time ◄── EfficientNet-B0 ◄┘
```

- **Input:** PNG/JPG scans, or 3D **NIfTI** MRI volumes (`.nii`, `.nii.gz`). For a volume, the API scores the middle 60% of slices in one batch and reports the most suspicious slice.
- **Output:** `prediction`, `confidence`, `normal_prob`, `tumor_prob`, a Grad-CAM image, the analysed image and the inference time. The React app can download a PDF report.
- **Errors:** wrong type (415), empty, corrupt or too-small image (400), file over 50 MB (413), unusable volume (422), model failure (500). `GET /health` reports status.

## Data

Two public datasets merged into one binary task (Normal vs Tumor) by `scripts/merge_datasets.py`:

| Dataset | Modality | Tumor classes | Normal class |
| --- | --- | --- | --- |
| BRISC 2025 | Brain MRI | glioma, meningioma, pituitary | no tumour |
| BUSI | Breast ultrasound | benign, malignant | normal |

Datasets are not included in this repository; download them into `Datasets/` and run the merge script.

## Model and training (`train.py`)

- EfficientNet-B0 starting from **ImageNet weights**, with the first convolution adapted to 1-channel grayscale (RGB filters summed into one channel).
- Stratified **train / validation split** (85/15 by organ and class); the **test set is used once**, at the end.
- Augmentation on training images only: flips, small rotations and crops, brightness and contrast jitter.
- Class-weighted cross-entropy, Adam (lr 1e-4), learning rate halved when validation F1 stalls, early stopping.
- The checkpoint with the best **validation F1 for Tumor** is kept. Test accuracy, precision, recall, F1 and the confusion matrix are written to `metrics.json`; `evaluate.py` also reports brain and breast separately.

## Run it

```bash
pip install torch torchvision fastapi uvicorn python-multipart pillow numpy scikit-learn grad-cam nibabel matplotlib pytest
python scripts/merge_datasets.py     # build merged_dataset/ from Datasets/
python train.py                      # train and report test metrics
python evaluate.py                   # metrics overall, brain only, breast only
uvicorn api:app --port 5001          # API + built React app at http://localhost:5001
pytest -q                            # API tests
```

Frontend development: `cd frontend && npm install && npm run dev`.

## Project structure

| Path | Purpose |
| --- | --- |
| `api.py` | FastAPI service: validation, inference, NIfTI slice scan, Grad-CAM |
| `train.py`, `metrics.py`, `evaluate.py` | Training with validation and early stopping; metrics |
| `models/efficientnet.py` | EfficientNet-B0 adapted to grayscale input |
| `src/dataset.py` | Dataset, training augmentation and evaluation transforms |
| `gradcam_utils.py` | Grad-CAM on the last feature block |
| `scripts/merge_datasets.py` | Merges BRISC 2025 and BUSI into one folder layout |
| `frontend/` | React (Vite) dashboard: upload, prediction, Grad-CAM, history, PDF report |
| `tests/test_api.py` | Tests for valid uploads and every rejected-input case |

See `CHANGES.md` for the latest improvements.

## Limitations

- The public datasets carry no patient IDs, so scans of one patient could fall in both train and test.
- Trained on two public datasets; images from another scanner or hospital may need re-validation.

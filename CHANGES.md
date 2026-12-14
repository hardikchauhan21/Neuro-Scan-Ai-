# NeuroScan AI: improvements

## 1. Proper validation (train.py, metrics.py, src/dataset.py)
- 15% of the training images become a **validation set**, split stratified by organ and class (seed 42).
- The checkpoint with the **best validation F1 for Tumor** is saved as `best_model.pth`, not the last epoch.
- The **test set is used once**, at the end, so the test score is honest.
- Final report includes **accuracy, precision, recall, F1 and the confusion matrix**, saved to `metrics.json`.

## 2. Better training (models/efficientnet.py, train.py)
- **Transfer learning:** starts from ImageNet weights. The first convolution's RGB weights are summed into one grayscale channel, so the pretrained filters still work on MRI and ultrasound.
- **Class-weighted loss:** inverse-frequency weights, so the smaller class is not ignored.
- **Learning-rate schedule:** halved when validation F1 stalls for 2 epochs.
- **Early stopping:** stops after 4 epochs without validation gain (max 20 epochs).

## 2b. Data augmentation (src/dataset.py)
- Training split only: horizontal flip, rotation up to 10 degrees, small random crop (90 to 100%), small brightness and contrast changes.
- Validation, test and the API all use the same plain preprocessing, so training and serving match.

## 3. API input validation and error handling (api.py)
| Bad input | Response |
| --- | --- |
| Wrong file type | 415, "Unsupported file type..." |
| Empty file | 400 |
| Corrupt or unreadable PNG/JPG | 400 |
| Image smaller than 32x32 | 400 |
| File over 50 MB | 413 |
| Corrupt NIfTI, or not 3D | 400 |
| NIfTI with no usable slices | 422 |
| Model failure | 500, logged on the server |
- Grad-CAM failure no longer breaks the request: the prediction is still returned.
- New `GET /health` endpoint for monitoring.
- CORS limited to the known frontend origins (set `ALLOWED_ORIGINS` to change), instead of allowing every website.
- Temporary NIfTI files are always deleted, even on errors.

## 4. Frontend safety fix (frontend/src/components/UploadCard.jsx)
- Before: if the backend failed, the app showed a **random fake prediction**.
- Now: it shows the real error message from the API. A medical app must never invent a result.

## 5. Automated tests (tests/test_api.py)
- 8 pytest tests: health check, a valid PNG, a NIfTI volume, and five kinds of bad upload. Run `pytest -q`.

## 6. Leakage check and honest metrics (scripts/check_leakage.py, evaluate.py, metrics.py)
- `scripts/check_leakage.py` hashes every scan (64-bit dHash) and flags test scans that are near-duplicates of a training scan (within 6 bits). It writes `merged_dataset/leakage_report.json` and a cleaned test list.
- `python evaluate.py --clean` scores the model only on test scans with no near-duplicate in training.
- Metrics now include specificity, balanced accuracy and the always-predict-the-majority-class baseline, overall and per organ.

## Remaining limits (data, not code)
- The public datasets carry no patient IDs, so two scans of one patient could fall in both train and test.
- Two public datasets only; a different scanner or hospital could shift performance (data drift).
- It is a screening aid, not a diagnosis: a doctor must confirm every result.

## How to run
```
pip install pytest nibabel grad-cam
python train.py        # retrain (downloads ImageNet weights once): prints and saves the honest test metrics
python evaluate.py     # test metrics overall, brain only, breast only
uvicorn api:app --port 5001
pytest -q              # 8 API tests
```
If you change the React code: `cd frontend && npm install && npm run build`.

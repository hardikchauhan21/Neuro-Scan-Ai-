"""The API's promises: valid scans get a full answer, everything else a clear refusal.

No patient images are shipped with the repo, so tests that need the model to accept a picture
open up the guard. The guard itself is tested in test_guard.py.
"""
import io
import math

import nibabel as nib
import numpy as np
import pytest
import torch
from PIL import Image

from src import settings


def png(size=(256, 256), seed=0):
    pixels = np.random.default_rng(seed).integers(0, 255, size[::-1], np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, "PNG")
    return buffer.getvalue()


def nifti(shape=(64, 64, 20), tmp=None):
    path = tmp / "volume.nii.gz"
    nib.save(nib.Nifti1Image(np.random.default_rng(0).random(shape, np.float32), np.eye(4)), path)
    return path.read_bytes()


def post(client, name, data):
    return client.post("/predict", files={"image": (name, data, "application/octet-stream")})


@pytest.fixture
def open_guard(predictor, monkeypatch):
    monkeypatch.setattr(predictor.guard, "limit", math.inf)


def test_health_and_readiness(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/ready").json()["status"] == "ready"


def test_scan_gets_a_complete_answer(client, open_guard):
    response = post(client, "scan.PNG", png())
    body = response.json()
    assert response.status_code == 200
    assert body["prediction"] in ("Normal", "Tumor")
    assert body["organ"] in ("brain", "breast")
    assert body["normal_prob"] + body["tumor_prob"] == pytest.approx(1, abs=1e-4)
    assert body["needs_review"] == (body["confidence"] < settings.REVIEW_BELOW)
    assert body["request_id"] == response.headers["X-Request-ID"]
    assert body["gradcam_image"]


@pytest.mark.parametrize("tumor, outlined", [(True, True), (True, False), (False, True), (False, False)])
def test_disagreeing_networks_are_marked_for_review(
        client, predictor, open_guard, monkeypatch, tumor, outlined):
    sure = torch.tensor([-50.0, 50.0] if tumor else [50.0, -50.0])
    monkeypatch.setitem(predictor.model.classifier[1]._parameters, "bias", torch.nn.Parameter(sure))
    monkeypatch.setitem(predictor.outliner.outline._parameters, "bias", torch.nn.Parameter(
        torch.tensor([1e3 if outlined else -1e3])))
    body = post(client, "scan.png", png()).json()
    assert body["prediction"] == ("Tumor" if tumor else "Normal")
    assert bool(body["outline_image"]) == (body["outline_share"] > 0) == outlined
    assert body["networks_disagree"] == body["needs_review"] == (tumor != outlined)


def test_low_confidence_is_marked_for_review(client, open_guard, monkeypatch):
    monkeypatch.setattr(settings, "REVIEW_BELOW", 1.1)
    assert post(client, "scan.png", png()).json()["needs_review"] is True


def test_picture_that_is_not_a_scan_is_refused(client):
    response = post(client, "holiday.png", png())
    assert response.status_code == 422
    assert "does not look like" in response.json()["detail"]


@pytest.mark.parametrize(("name", "data", "status"), [
    ("bad.png", b"not an image", 400),
    ("truncated.png", png()[:2000], 400),
    ("empty.png", b"", 400),
    ("notes.txt", b"hello", 415),
    ("tiny.png", png((8, 8)), 400),
    ("broken.nii", b"garbage", 400),
])
def test_bad_uploads_are_refused(client, name, data, status):
    response = post(client, name, data)
    assert response.status_code == status
    assert response.json()["detail"]


def test_oversized_inputs_are_refused(client, monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "MAX_PIXELS", 1000)
    monkeypatch.setattr(settings, "MAX_VOXELS", 1000)
    assert post(client, "huge.png", png()).status_code == 413
    assert post(client, "huge.nii.gz", nifti(tmp=tmp_path)).status_code == 413
    monkeypatch.setattr(settings, "MAX_UPLOAD_BYTES", 10)
    assert post(client, "scan.png", png()).status_code == 413


def test_nifti_volume(client, open_guard, tmp_path):
    assert post(client, "volume.nii.gz", nifti(tmp=tmp_path)).status_code == 200


def test_flat_volume_is_refused(client, tmp_path):
    path = tmp_path / "flat.nii"
    nib.save(nib.Nifti1Image(np.zeros((64, 64, 10), np.float32), np.eye(4)), path)
    assert post(client, "flat.nii", path.read_bytes()).status_code == 422


def test_file_names_stay_out_of_the_logs(client, open_guard, caplog):
    with caplog.at_level("INFO"):
        post(client, "jane_doe.png", png())
        post(client, "jane_doe.txt", b"hello")
    assert "outcome=" in caplog.text
    assert "jane" not in caplog.text


def test_metrics_and_model_info(client):
    assert "neuroscan_results_total" in client.get("/metrics").text
    evaluation = client.get("/model-info").json()["evaluation"]
    assert evaluation["test"]["all"]["n"] == 1157

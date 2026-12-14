"""API tests. Run from the project folder:  pytest -q"""
import io
import os
import sys
import tempfile

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import api  # noqa: E402

client = TestClient(api.app)


def png_bytes(size=256):
    buf = io.BytesIO()
    Image.fromarray((np.random.rand(size, size) * 255).astype("uint8")).save(buf, "PNG")
    return buf.getvalue()


def post(name, data):
    return client.post("/predict", files={"image": (name, data, "application/octet-stream")})


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_valid_png_returns_prediction():
    r = post("scan.png", png_bytes())
    assert r.status_code == 200
    body = r.json()
    assert body["prediction"] in ("Normal", "Tumor")
    assert abs(body["normal_prob"] + body["tumor_prob"] - 1) < 1e-4


@pytest.mark.parametrize("name,data,status", [
    ("bad.png", b"not an image", 400),
    ("empty.png", b"", 400),
    ("notes.txt", b"hello", 415),
    ("tiny.png", png_bytes(8), 400),
    ("broken.nii", b"garbage", 400),
])
def test_bad_uploads_are_rejected(name, data, status):
    r = post(name, data)
    assert r.status_code == status
    assert "detail" in r.json()


def test_nifti_volume():
    nib = pytest.importorskip("nibabel")
    path = tempfile.mktemp(suffix=".nii.gz")
    nib.save(nib.Nifti1Image(np.random.rand(64, 64, 20).astype("float32"), np.eye(4)), path)
    with open(path, "rb") as f:
        r = post("vol.nii.gz", f.read())
    os.remove(path)
    assert r.status_code == 200

import base64
import io
import logging
import os
import tempfile
import time

import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

from gradcam_utils import generate_gradcam
from models.efficientnet import create_model

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("neuroscan")

app = FastAPI(title="Tumor Detection API")

# Only the known frontend origins may call the API from a browser.
# Override with: ALLOWED_ORIGINS="https://my-site.com" uvicorn api:app
ALLOWED_ORIGINS = os.environ.get(
    "ALLOWED_ORIGINS", "http://localhost:5173,http://localhost:5001,http://127.0.0.1:5173"
).split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# ----------------------------------------------------------
# Model: loaded once at startup, kept in eval mode
# ----------------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = create_model(pretrained=False)
model.load_state_dict(torch.load("best_model.pth", map_location=DEVICE, weights_only=True))
model.to(DEVICE)
model.eval()

# Must match EVAL_TRANSFORM in src/dataset.py
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5]),
])

classes = ["Normal", "Tumor"]

# ----------------------------------------------------------
# Input validation
# ----------------------------------------------------------
MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB, enough for a NIfTI volume
IMAGE_EXTS = (".png", ".jpg", ".jpeg")
NIFTI_EXTS = (".nii", ".nii.gz")
MIN_SIDE = 32  # pixels


def bad_request(message, status=400):
    raise HTTPException(status_code=status, detail=message)


def load_2d_image(contents):
    """Decode PNG/JPG bytes into a grayscale PIL image, or raise 400."""
    try:
        img = Image.open(io.BytesIO(contents))
        img.verify()  # detects truncated / corrupt files
        img = Image.open(io.BytesIO(contents)).convert("L")
    except (UnidentifiedImageError, OSError, SyntaxError):
        bad_request("The file is not a valid PNG or JPG image, or it is corrupted.")
    if min(img.size) < MIN_SIDE:
        bad_request(f"Image is too small ({img.size[0]}x{img.size[1]}); need at least {MIN_SIDE}x{MIN_SIDE}.")
    return img


def best_nifti_slice(contents, suffix):
    """Score the middle 60% of slices in one batch; return the most suspicious one."""
    import nibabel as nib

    tmp_name = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tfile:
            tfile.write(contents)
            tmp_name = tfile.name
        try:
            data = nib.load(tmp_name).get_fdata()
        except Exception:
            bad_request("The file is not a valid NIfTI volume, or it is corrupted.")
        if data.ndim < 3:
            bad_request("The NIfTI file must be a 3D volume.")

        num_slices = data.shape[2]
        slices, tensors = [], []
        for i in range(int(num_slices * 0.2), int(num_slices * 0.8)):
            s = data[:, :, i]
            if np.max(s) > np.min(s):  # skip empty / constant slices
                s = (s - np.min(s)) / (np.max(s) - np.min(s))
                s = np.rot90((s * 255).astype(np.uint8))
                pil = Image.fromarray(s).convert("L")
                slices.append(pil)
                tensors.append(transform(pil))
        if not tensors:
            bad_request("The volume has no usable (non-empty) slices.", status=422)

        with torch.no_grad():
            probs = torch.softmax(model(torch.stack(tensors).to(DEVICE)), dim=1)
        best = torch.argmax(probs[:, 1]).item()
        return slices[best], tensors[best].unsqueeze(0).to(DEVICE)
    finally:
        if tmp_name and os.path.exists(tmp_name):
            os.remove(tmp_name)


def to_b64_jpeg(pil_img):
    buf = io.BytesIO()
    pil_img.convert("RGB").save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode()


# ----------------------------------------------------------
# Endpoints
# ----------------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok", "device": str(DEVICE)}


@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    start_time = time.time()

    filename = (image.filename or "").lower()
    if not filename.endswith(IMAGE_EXTS + NIFTI_EXTS):
        bad_request("Unsupported file type. Upload a PNG, JPG, .nii or .nii.gz file.", status=415)

    contents = await image.read()
    if not contents:
        bad_request("The uploaded file is empty.")
    if len(contents) > MAX_UPLOAD_BYTES:
        bad_request("The file is larger than 50 MB.", status=413)

    if filename.endswith(NIFTI_EXTS):
        suffix = ".nii.gz" if filename.endswith(".nii.gz") else ".nii"
        img, img_tensor = best_nifti_slice(contents, suffix)
    else:
        img = load_2d_image(contents)
        img_tensor = transform(img).unsqueeze(0).to(DEVICE)

    try:
        with torch.no_grad():
            probabilities = torch.softmax(model(img_tensor), dim=1)[0]
    except Exception:
        log.exception("Inference failed for %s", filename)
        raise HTTPException(status_code=500, detail="Model inference failed. Please try again.")

    pred_class = int(torch.argmax(probabilities).item())

    # Grad-CAM is a nice-to-have: if it fails, still return the prediction.
    try:
        gradcam_b64 = to_b64_jpeg(Image.fromarray(
            generate_gradcam(model=model, image_tensor=img_tensor, original_image=img)
        ))
    except Exception:
        log.exception("Grad-CAM generation failed")
        gradcam_b64 = None

    return {
        "prediction": classes[pred_class],
        "confidence": probabilities[pred_class].item(),
        "normal_prob": probabilities[0].item(),
        "tumor_prob": probabilities[1].item(),
        "gradcam_image": gradcam_b64,
        "original_image": "data:image/jpeg;base64," + to_b64_jpeg(img),
        "inference_time": f"{(time.time() - start_time):.3f}",
    }


# ----------------------------------------------------------
# Serve the built React app
# ----------------------------------------------------------
frontend_dist = os.path.join(os.path.dirname(__file__), "frontend", "dist")
if os.path.exists(frontend_dist):
    app.mount("/", StaticFiles(directory=frontend_dist, html=True), name="frontend")
else:
    log.warning("Frontend dist folder not found at %s", frontend_dist)

"""Turn an uploaded file into a prediction. Used by both the API and predict.py."""
import io
import tempfile
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from PIL import Image, UnidentifiedImageError

from models.efficientnet import load_model
from models.outliner import load_outliner
from src import settings
from src.cam import class_activation, overlay
from src.dataset import EVAL_TRANSFORM
from src.guard import ScanGuard
from src.outline import draw, to_mask

CLASSES = ("Normal", "Tumor")
IMAGE_EXTS = (".png", ".jpg", ".jpeg")
NIFTI_EXTS = (".nii", ".nii.gz")
MAX_SLICES = 96


class ScanError(ValueError):
    """The upload cannot be analysed. `status` is the HTTP code the API answers with."""

    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


@dataclass
class Analysis:
    prediction: str
    confidence: float
    normal_prob: float
    tumor_prob: float
    organ: str
    needs_review: bool  # not confident, or the two networks disagree
    networks_disagree: bool
    distance: float  # from the guard, logged to watch for drift
    scan: Image.Image  # the image that was scored
    heatmap: Image.Image
    outline: Image.Image | None  # the scan with the suspected tumor outlined
    outline_share: float  # part of the image inside the outline


def read_image(data):
    try:
        image = Image.open(io.BytesIO(data), formats=("PNG", "JPEG"))
        if image.width * image.height > settings.MAX_PIXELS:
            raise ScanError("The image has too many pixels.", 413)
        image = image.convert("L")
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as error:
        raise ScanError("The file is not a valid PNG or JPG image, or it is corrupted.") from error
    if min(image.size) < settings.MIN_SIDE:
        raise ScanError(f"The image is too small; each side needs {settings.MIN_SIDE} pixels or more.")
    return [image]


def read_volume(data, suffix):
    """Slices from the middle 60% of a 3D volume, each stretched to the full gray range."""
    with tempfile.NamedTemporaryFile(suffix=suffix) as file:
        file.write(data)
        file.flush()
        try:
            volume = nib.load(file.name)
            shape = volume.shape
            if len(shape) < 3:
                raise ScanError("The NIfTI file must be a 3D volume.")
            # Checked from the header, before a small file can unpack into gigabytes.
            if np.prod(shape, dtype=float) > settings.MAX_VOXELS:
                raise ScanError("The volume is too large.", 413)
            voxels = np.asarray(volume.dataobj, dtype=np.float32)
        except ScanError:
            raise
        except Exception as error:  # nibabel raises many types for damaged files
            raise ScanError("The file is not a valid NIfTI volume, or it is corrupted.") from error

    voxels = np.nan_to_num(voxels.reshape(*shape[:3], -1)[..., 0])
    first, last = int(shape[2] * 0.2), int(np.ceil(shape[2] * 0.8))
    chosen = np.unique(np.linspace(first, last - 1, min(MAX_SLICES, last - first)).astype(int))
    slices = []
    for i in chosen:
        plane = voxels[:, :, i]
        low, high = plane.min(), plane.max()
        if high > low:
            slices.append(Image.fromarray(np.rot90((plane - low) / (high - low) * 255).astype(np.uint8)))
    if not slices or min(slices[0].size) < settings.MIN_SIDE:
        raise ScanError("The volume has no usable slices.", 422)
    return slices


def read_scan(data, filename):
    """Decode an upload into one or more grayscale slices, or raise ScanError."""
    name = filename.lower()
    if not name.endswith(IMAGE_EXTS + NIFTI_EXTS):
        raise ScanError("Unsupported file type. Upload a PNG, JPG, .nii or .nii.gz file.", 415)
    if not data:
        raise ScanError("The uploaded file is empty.")
    if name.endswith(IMAGE_EXTS):
        return read_image(data)
    return read_volume(data, ".nii.gz" if name.endswith(".gz") else ".nii")


class Predictor:
    def __init__(self, model_path=settings.MODEL_PATH, guard_path=settings.GUARD_PATH,
                 outline_path=settings.OUTLINE_PATH):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = load_model(Path(model_path), self.device)
        self.outliner = load_outliner(Path(outline_path), self.device)
        self.guard = ScanGuard.load(guard_path)

    @torch.inference_mode()
    def analyse(self, slices):
        """Score every slice and report the most suspicious one that looks like a real scan."""
        batch = torch.stack([EVAL_TRANSFORM(s) for s in slices])
        maps = torch.cat([self.model.features(part.to(self.device)) for part in batch.split(16)])
        pooled = torch.flatten(self.model.avgpool(maps), 1)
        probs = torch.softmax(self.model.classifier(pooled), 1).cpu().numpy()
        features = pooled.cpu().numpy()

        distance = self.guard.distance(features)
        usable = distance <= self.guard.limit
        if not usable.any():
            raise ScanError(
                "This does not look like a brain MRI or a breast ultrasound image, "
                "so the model cannot judge it.", 422)
        best = int(np.where(usable, probs[:, 1], -1).argmax())
        label = int(probs[best].argmax())
        confidence = float(probs[best, label])
        cam = class_activation(self.model, maps[best:best + 1], label, (224, 224))
        # A second network, trained to outline tumors, acts as a second opinion.
        mask, _ = to_mask(self.outliner(batch[best:best + 1].to(self.device))[1][0])
        disagree = bool(mask.any()) != (label == 1)
        return Analysis(
            prediction=CLASSES[label], confidence=confidence,
            normal_prob=float(probs[best, 0]), tumor_prob=float(probs[best, 1]),
            organ=self.guard.organ(features[best:best + 1])[0],
            needs_review=confidence < settings.REVIEW_BELOW or disagree, networks_disagree=disagree,
            distance=float(distance[best]), scan=slices[best], heatmap=overlay(slices[best], cam),
            outline=draw(slices[best], mask) if mask.any() else None, outline_share=float(mask.mean()))

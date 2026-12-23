"""Counterfactual scans: the same image with the tumour covered up.

A model that looks at the tumour should change its answer when the tumour is gone. The control
covers a patch of the same shape somewhere else, which should change nothing.

There are several ways to cover a patch, because a model can learn to spot one kind of edit
instead of learning what a tumour looks like.
"""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

SIZE = 224
METHODS = ("telea", "ns", "mirror", "donor", "shift")


def find_masks(path, masks_root):
    """Mask files for a merged image, undoing the names given by scripts/merge_datasets.py."""
    path, masks_root = Path(path), Path(masks_root)
    organ, stem = path.stem.split("_", 1)
    split = path.parts[-4]  # .../<train|test>/<organ>/<class>/<file>
    if organ == "brain":
        found = [masks_root / f"brisc2025/segmentation_task/{split}/masks/{stem}.png"]
    else:
        folder = masks_root / "Dataset_BUSI_with_GT" / stem.split(" ")[0]
        found = [folder / f"{stem}_mask.png", *(folder / f"{stem}_mask_{i}.png" for i in (1, 2))]
    return [p for p in found if p.exists()]


def load_mask(paths):
    mask = np.zeros((SIZE, SIZE), bool)
    for p in paths:
        mask |= np.asarray(Image.open(p).convert("L").resize((SIZE, SIZE), Image.NEAREST)) > 127
    return mask


def load_scan(path):
    return np.array(Image.open(path).convert("L").resize((SIZE, SIZE), Image.BILINEAR))


def grow(mask, pixels=9):
    """Widen the outline a little so the tumour's bright rim goes too."""
    return cv2.dilate(mask.astype(np.uint8), np.ones((pixels, pixels), np.uint8))


def blend(scan, patch, source):
    """Copy `source` into the patch with a soft edge."""
    soft = np.maximum(cv2.GaussianBlur(patch.astype(np.float32), (0, 0), 3), patch)
    return (scan * (1 - soft) + source * soft).astype(np.uint8)


def erase(scan, patch, method="telea", donor=None):
    """Cover the patch, or return None if this method cannot do it on this scan.

    telea, ns  smooth painting from the patch border
    mirror     tissue from the opposite side of the same scan
    donor      the same spot of another scan, matched in brightness
    shift      tissue from right beside the patch
    """
    if method in ("telea", "ns"):
        return cv2.inpaint(scan, patch, 5, cv2.INPAINT_TELEA if method == "telea" else cv2.INPAINT_NS)
    if method == "mirror":
        return None if (patch & patch[:, ::-1]).any() else blend(scan, patch, scan[:, ::-1])
    if method == "donor":
        ring = grow(patch, 15) - patch
        gain = (scan[ring > 0].mean() + 1) / (donor[ring > 0].mean() + 1)
        return blend(scan, patch, np.clip(donor * np.clip(gain, 0.5, 2), 0, 255))
    rows, cols = np.nonzero(patch)
    height, width = np.ptp(rows) + 1, np.ptp(cols) + 1
    for offset in ((0, width), (0, -width), (height, 0), (-height, 0)):
        moved = np.roll(scan, offset, (0, 1))
        if (moved[patch > 0] > 25).mean() > 0.9:  # tissue, not black background
            return blend(scan, patch, moved)
    return None


def move_patch(scan, patch, rng, avoid=None, tries=50):
    """The same shape somewhere else on tissue, clear of `avoid`. None if there is no room."""
    for _ in range(tries):
        moved = np.roll(patch, (rng.integers(SIZE), rng.integers(SIZE)), (0, 1))
        if (avoid is None or not (moved & avoid).any()) and scan[moved > 0].mean() > 30:
            return moved
    return None

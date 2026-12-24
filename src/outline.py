"""Turn the network's 56 x 56 outline scores into a drawing on the scan."""
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

SIZE = 224
MIN_AREA = 40  # pixels; smaller specks are not drawn


def to_mask(scores):
    """(True where the network sees tumor, the probability of each pixel), both 224 x 224."""
    large = F.interpolate(scores[None, None].float(), size=(SIZE, SIZE), mode="bilinear", align_corners=False)
    heat = torch.sigmoid(large)[0, 0].cpu().numpy()
    count, parts, stats, _ = cv2.connectedComponentsWithStats((heat > 0.5).astype(np.uint8))
    keep = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= MIN_AREA]
    return np.isin(parts, keep), heat


def dice(drawn, truth):
    """Overlap of two outlines: 1 is a perfect match, 0 means they do not touch."""
    return 2 * (drawn & truth).sum() / max(1, drawn.sum() + truth.sum())


def draw(scan, mask):
    """The scan with a thin outline around each marked area."""
    big = 2 * SIZE
    canvas = np.asarray(scan.convert("RGB").resize((big, big), Image.BILINEAR)).copy()
    smooth = cv2.resize(mask.astype(np.float32), (big, big), interpolation=cv2.INTER_LINEAR) > 0.5
    edges, _ = cv2.findContours(smooth.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(canvas, edges, -1, (255, 196, 0), 2, cv2.LINE_AA)
    return Image.fromarray(canvas)

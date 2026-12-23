"""Grad-CAM for EfficientNet-B0 without a backward pass.

The network ends in global average pooling and one linear layer, so the gradient of a class
score with respect to feature map k is the constant w[class, k] / (H * W). Grad-CAM therefore
reduces to a weighted sum of the last feature maps, and one forward pass gives both the
prediction and the heatmap. tests/test_cam.py checks this against pytorch-grad-cam.
"""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def class_activation(model, feature_maps, class_idx, size):
    """Heatmap in [0, 1] with shape `size` for one image's feature maps (1, C, H, W)."""
    weights = model.classifier[1].weight[class_idx]
    cam = torch.relu(torch.einsum("k,khw->hw", weights, feature_maps[0]))
    cam = F.interpolate(cam[None, None], size=size, mode="bilinear", align_corners=False)[0, 0]
    cam = cam - cam.min()
    return (cam / cam.max().clamp_min(1e-8)).cpu().numpy()


def overlay(image, cam):
    """Blend a blue-to-red heatmap over a grayscale PIL image."""
    gray = np.asarray(image.convert("L").resize(cam.shape[::-1]), dtype=np.float32) / 255
    ramp = np.stack([1.5 - np.abs(4 * cam - c) for c in (3, 2, 1)], axis=-1).clip(0, 1)
    mixed = ramp + gray[..., None]
    return Image.fromarray((255 * mixed / mixed.max()).astype(np.uint8))

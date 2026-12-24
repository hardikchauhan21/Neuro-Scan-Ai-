"""Run the model over a list of scans and return both logits and penultimate features."""
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.dataset import TumorDataset


def forward_features(model, batch):
    """EfficientNet split in two: 1280 pooled features, then the logits made from them."""
    features = torch.flatten(model.avgpool(model.features(batch)), 1)
    return features, model.classifier(features)


@torch.inference_mode()
def extract(model, samples, device, batch_size=32):
    """Return (features, logits, labels) as numpy arrays, in the order of `samples`."""
    model.eval()
    loader = DataLoader(TumorDataset(samples=samples), batch_size=batch_size, num_workers=2)
    features, logits, labels = [], [], []
    for images, y in loader:
        f, z = forward_features(model, images.to(device))
        features.append(f.cpu())
        logits.append(z.cpu())
        labels.append(y)
    return tuple(torch.cat(x).numpy() for x in (features, logits, labels))


@torch.inference_mode()
def extract_arrays(model, scans, device, batch_size=64):
    """Features of scans that are already 224 x 224 arrays with values from 0 to 255."""
    model.eval()
    features = []
    for start in range(0, len(scans), batch_size):
        batch = torch.from_numpy(scans[start:start + batch_size].astype(np.float32))[:, None] / 127.5 - 1
        features.append(forward_features(model, batch.to(device))[0].cpu())
    return torch.cat(features).numpy()

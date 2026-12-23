"""Safety checks around the classifier.

1. Is this a scan at all? The classifier must answer Normal or Tumor for any picture, and it
   called most ordinary photos a confident "Normal". The guard learns the subspace that the
   features of real scans occupy (PCA) and rejects images that fall far outside it. Features
   are scaled to unit length first: blank or noisy pictures give weak features, which would
   otherwise look "close" to everything.
2. Which organ is it? The nearest training centre tells brain from breast, so the API can
   report the accuracy that applies to this kind of scan.
"""
from dataclasses import dataclass

import numpy as np

ORGANS = ("brain", "breast")


def unit(features):
    return features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-8)


@dataclass
class ScanGuard:
    mean: np.ndarray
    components: np.ndarray  # (k, 1280)
    organ_centres: np.ndarray  # (2, k), same order as ORGANS
    limit: float

    @classmethod
    def fit(cls, features, organs, val_features, n_components=128, keep=0.99):
        """Learn from training scans; set the limit so `keep` of validation scans pass."""
        features = unit(features)
        mean = features.mean(axis=0)
        _, _, vt = np.linalg.svd(features - mean, full_matrices=False)
        components = vt[:n_components]
        projected = (features - mean) @ components.T
        organs = np.asarray(organs)
        centres = np.stack([projected[organs == o].mean(axis=0) for o in ORGANS])
        guard = cls(mean, components, centres, limit=0.0)
        guard.limit = float(np.quantile(guard.distance(val_features), keep))
        return guard

    def distance(self, features):
        """Squared distance from each image's features to the subspace of real scans."""
        centred = unit(features) - self.mean
        return (centred**2).sum(axis=1) - ((centred @ self.components.T) ** 2).sum(axis=1)

    def is_scan(self, features):
        return self.distance(features) <= self.limit

    def organ(self, features):
        projected = (unit(features) - self.mean) @ self.components.T
        gaps = ((projected[:, None] - self.organ_centres[None]) ** 2).sum(axis=2)
        return [ORGANS[i] for i in gaps.argmin(axis=1)]

    def save(self, path):
        np.savez_compressed(path, **{k: np.asarray(v, np.float32) for k, v in vars(self).items()})

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as d:
            return cls(d["mean"], d["components"], d["organ_centres"], float(d["limit"]))

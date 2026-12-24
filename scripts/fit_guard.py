"""Fit the scan guard on the training scans of all collections and save guard.npz.

Run after training:  python scripts/fit_guard.py
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from models.efficientnet import load_model  # noqa: E402
from scripts.evaluate_external import DATA  # noqa: E402
from src.dataset import list_samples  # noqa: E402
from src.features import extract, extract_arrays  # noqa: E402
from src.guard import ScanGuard  # noqa: E402
from train import SEED, VAL_FRAC, stratified_split  # noqa: E402


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(ROOT / "best_model.pth", device)
    train, val = stratified_split(list_samples(str(ROOT / "merged_dataset/train")), VAL_FRAC, SEED)
    features, _, _ = extract(model, train, device)
    val_features, _, _ = extract(model, val, device)
    organs = [s[2] for s in train]

    # One in ten patients of the other hospitals goes to the validation scans, whole.
    with np.load(DATA) as file:
        keep = file["side"] == "train"
        scans, patient, source = file["scan"][keep], file["patient"][keep], file["source"][keep]
    names = np.random.default_rng(SEED).permutation(np.unique(patient))
    held = np.isin(patient, names[: len(names) // 10])
    outside = extract_arrays(model, scans, device)
    features = np.concatenate([features, outside[~held]])
    val_features = np.concatenate([val_features, outside[held]])
    organs += ["breast" if s.startswith("busbra") else "brain" for s in source[~held]]

    guard = ScanGuard.fit(features, organs, val_features)
    guard.save(ROOT / "guard.npz")
    print(f"Saved guard.npz (limit {guard.limit:.3f}, {len(features)} training scans)")


if __name__ == "__main__":
    main()

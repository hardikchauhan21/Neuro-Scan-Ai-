"""Fit the scan guard on the training scans and save guard.npz.

Run after training:  python scripts/fit_guard.py
"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from models.efficientnet import load_model  # noqa: E402
from src.dataset import list_samples  # noqa: E402
from src.features import extract  # noqa: E402
from src.guard import ScanGuard  # noqa: E402
from train import SEED, VAL_FRAC, stratified_split  # noqa: E402


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(ROOT / "best_model.pth", device)
    train, val = stratified_split(list_samples(str(ROOT / "merged_dataset/train")), VAL_FRAC, SEED)
    features, _, _ = extract(model, train, device)
    val_features, _, _ = extract(model, val, device)
    guard = ScanGuard.fit(features, [s[2] for s in train], val_features)
    guard.save(ROOT / "guard.npz")
    print(f"Saved guard.npz (limit {guard.limit:.3f}, {len(train)} training scans)")


if __name__ == "__main__":
    main()

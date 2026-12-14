"""Evaluate best_model.pth on the test set, overall and per organ.

  python evaluate.py           all test scans
  python evaluate.py --clean   only test scans with no near-duplicate in train
                               (run scripts/check_leakage.py first)
"""
import argparse
import json
import os

import torch
from torch.utils.data import DataLoader

from src.dataset import TumorDataset, list_samples
from models.efficientnet import create_model
from metrics import compute_metrics, predict_all

ap = argparse.ArgumentParser()
ap.add_argument("--clean", action="store_true")
args = ap.parse_args()

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)
model = create_model().to(device)
model.load_state_dict(torch.load("best_model.pth", map_location=device, weights_only=True))

samples = list_samples("merged_dataset/test")
if args.clean:
    path = "merged_dataset/clean_test.txt"
    if not os.path.exists(path):
        raise SystemExit("Run python scripts/check_leakage.py first.")
    keep = set(open(path).read().splitlines())
    samples = [s for s in samples if s[0] in keep]

results = {}
for name, subset in [
    ("all", samples),
    ("brain", [s for s in samples if s[2] == "brain"]),
    ("breast", [s for s in samples if s[2] == "breast"]),
]:
    if not subset:
        continue
    loader = DataLoader(TumorDataset(samples=subset), batch_size=32, shuffle=False)
    y_true, y_pred = predict_all(model, loader, device)
    results[name] = {"n": len(subset), **compute_metrics(y_true, y_pred)}

label = "CLEAN test set (near-duplicates of training scans removed)" if args.clean else "Full test set"
print(label)
print(f"{'':<8}{'n':>6}{'acc':>8}{'recall':>8}{'specif':>8}{'bal_acc':>9}{'F1':>7}{'baseline':>10}")
for name, m in results.items():
    print(f"{name:<8}{m['n']:>6}{m['accuracy']:>8.3f}{m['recall']:>8.3f}{m['specificity']:>8.3f}"
          f"{m['balanced_accuracy']:>9.3f}{m['f1']:>7.3f}{m['baseline_accuracy']:>10.3f}")

out = "metrics_clean.json" if args.clean else "metrics_test.json"
with open(out, "w") as f:
    json.dump(results, f, indent=2)
print(f"Saved {out}")

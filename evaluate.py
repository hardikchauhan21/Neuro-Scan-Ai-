"""Evaluate best_model.pth on the test set, overall and per organ."""
import json

import torch
from torch.utils.data import DataLoader

from src.dataset import TumorDataset, list_samples
from models.efficientnet import create_model
from metrics import compute_metrics, predict_all

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

model = create_model().to(device)
model.load_state_dict(torch.load("best_model.pth", map_location=device, weights_only=True))

samples = list_samples("merged_dataset/test")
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
    results[name] = compute_metrics(y_true, y_pred)
    results[name]["n"] = len(subset)

print(json.dumps(results, indent=2))

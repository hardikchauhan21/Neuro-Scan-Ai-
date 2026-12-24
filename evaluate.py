"""Evaluate the saved model and write reports/evaluation.json, which the web app displays.

  python evaluate.py                       needs merged_dataset/ (scripts/merge_datasets.py)
  python evaluate.py --photos some_folder  also test the guard on images that are not scans

Reports the test set, each organ separately, the "needs review" rule, the guard, and the comparison
with the first model. The served model was trained without any near-copy of a test scan, so the whole
test set is new to it. The first model's own report is reports/evaluation_original.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from metrics import compute_metrics
from models.efficientnet import load_model
from src.dataset import EVAL_TRANSFORM, list_samples
from src.features import extract, forward_features
from src.guard import ORGANS, ScanGuard
from src.settings import REVIEW_BELOW

COMPARISON = Path("reports/counterfactual.json")
# Patients from other hospitals, before and after training on more than one (scripts/evaluate_external.py)
EXTERNAL = {"before": Path("reports/external_before.json"), "after": Path("reports/external.json")}
OUT = Path("reports/evaluation.json")


def softmax(logits):
    z = np.exp(logits - logits.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


def by_organ(labels, probs, organs):
    out = {}
    for name in ("all", *ORGANS):
        m = np.ones(len(labels), bool) if name == "all" else organs == name
        if m.any():
            y, p = labels[m].tolist(), probs[m, 1]
            out[name] = {"n": int(m.sum()), **compute_metrics(y, probs[m].argmax(1).tolist(), p)}
    return out


def review_rule(labels, probs, organs):
    """What happens if scans below the confidence limit go to a person instead."""
    confident = probs.max(axis=1) >= REVIEW_BELOW
    correct = probs.argmax(axis=1) == labels
    out = {"review_below": REVIEW_BELOW}
    for name in ("all", *ORGANS):
        m = np.ones(len(labels), bool) if name == "all" else organs == name
        missed = confident & ~correct & (labels == 1) & m
        out[name] = {
            "answered": round(float(confident[m].mean()), 4),
            "accuracy_when_answered": round(float(correct[m & confident].mean()), 4),
            "tumors_called_normal_when_answered": int(missed.sum()),
        }
    return out


def drawn_pictures(seed=0):
    """Noise, blank, gradient and simple-shape pictures: easy to make, easy to be fooled by."""
    rng = np.random.default_rng(seed)
    ramp = np.linspace(0, 255, 224)[None].repeat(224, 0)
    rows, cols = np.mgrid[:224, :224]
    for i in range(25):
        yield rng.integers(0, 255, (224, 224))
        yield np.full((224, 224), i * 10)
        yield np.rot90(ramp * (i + 1) / 25, i % 4)
        radius = rng.integers(30, 100)
        yield 200 * ((rows - 112) ** 2 + (cols - 112) ** 2 < radius**2)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--photos", type=Path, help="folder of JPG/PNG images that are not scans")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model("best_model.pth", device)
    guard = ScanGuard.load("guard.npz")

    samples = list_samples("merged_dataset/test")
    features, logits, labels = extract(model, samples, device)
    probs, organs = softmax(logits), np.array([s[2] for s in samples])
    report = {"test": by_organ(labels, probs, organs)}
    report["review_rule"] = review_rule(labels, probs, organs)
    report["guard"] = {
        "test_scans_accepted": round(float(guard.is_scan(features).mean()), 4),
        "organ_accuracy": round(float((np.array(guard.organ(features)) == organs).mean()), 4),
    }
    drawn = torch.stack([EVAL_TRANSFORM(Image.fromarray(np.uint8(a))) for a in drawn_pictures()])
    with torch.inference_mode():
        f = forward_features(model, drawn.to(device))[0].cpu().numpy()
    report["guard"]["drawn_pictures"] = {
        "n": len(f), "rejected": round(float(1 - guard.is_scan(f).mean()), 4)}
    if args.photos:
        paths = sorted(p for p in args.photos.rglob("*") if p.suffix.lower() in {".jpg", ".png"})
        f, z, _ = extract(model, [(str(p), 0, "photo") for p in paths], device)
        p = softmax(z)
        report["guard"]["photos"] = {
            "n": len(paths),
            "rejected": round(float(1 - guard.is_scan(f).mean()), 4),
            "called_normal_without_guard": round(float((p.argmax(1) == 0).mean()), 4),
            "mean_confidence_without_guard": round(float(p.max(1).mean()), 4),
        }

    if COMPARISON.exists():
        report["comparison"] = json.loads(COMPARISON.read_text())
    if all(p.exists() for p in EXTERNAL.values()):
        report["external"] = {k: json.loads(p.read_text()) for k, p in EXTERNAL.items()}
    OUT.parent.mkdir(exist_ok=True)
    if OUT.exists():  # keep the sections written by scripts/evaluate_*.py
        old = json.loads(OUT.read_text())
        others = ("gradcam", "erasure", "outlines", "second_opinion", "outliner_own_answer")
        report |= {k: old[k] for k in others if k in old}
    OUT.write_text(json.dumps(report, indent=2) + "\n")

    for name, m in report["test"].items():
        print(f"{name:<8}n={m['n']:<6}accuracy {m['accuracy']:.3f}  "
              f"recall {m['recall']:.3f}  specificity {m['specificity']:.3f}")
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()

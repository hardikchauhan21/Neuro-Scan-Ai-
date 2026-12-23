"""Does the model still say "Tumor" after the tumour has been painted out of the scan?

  python scripts/evaluate_erasure.py --masks Datasets
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from metrics import wilson_interval  # noqa: E402
from models.efficientnet import load_model  # noqa: E402
from src.dataset import EVAL_TRANSFORM, list_samples  # noqa: E402
from src.erasure import erase, find_masks, grow, load_mask, load_scan, move_patch  # noqa: E402


@torch.inference_mode()
def erasure_test(model, samples, masks_root, method="telea", seed=0, donors=None):
    """Share of detected tumours still called "Tumor" with the tumour, or a control patch, erased."""
    rng = np.random.default_rng(seed)
    probabilities = {}
    for path, label, organ in samples:
        mask = load_mask(find_masks(path, masks_root)) if label == 1 else np.zeros(1, bool)
        if not mask.any():
            continue
        scan, patch = load_scan(path), grow(mask)
        elsewhere = move_patch(scan, patch, rng, avoid=patch)
        if elsewhere is None:
            continue
        donor = load_scan(donors[organ][rng.integers(len(donors[organ]))]) if donors else None
        views = [scan, erase(scan, patch, method, donor), erase(scan, elsewhere, method, donor)]
        if any(v is None for v in views):
            continue
        batch = torch.stack([EVAL_TRANSFORM(Image.fromarray(v)) for v in views])
        p = torch.softmax(model(batch), 1)[:, 1].numpy()
        if p[0] > 0.5:
            probabilities.setdefault(organ, []).append(p)
    result = {}
    for organ, rows in probabilities.items():
        still = np.array(rows) > 0.5
        n, erased, control = len(rows), int(still[:, 1].sum()), int(still[:, 2].sum())
        result[organ] = {
            "n": n,
            "still_tumor_after_erasing_tumor": round(erased / n, 4),
            "still_tumor_after_erasing_tumor_95ci": wilson_interval(erased, n),
            "still_tumor_after_erasing_elsewhere": round(control / n, 4),
        }
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--masks", type=Path, default=ROOT / "Datasets")
    ap.add_argument("--model", type=Path, default=ROOT / "best_model.pth")
    args = ap.parse_args()
    result = erasure_test(load_model(args.model), list_samples(str(ROOT / "merged_dataset/test")),
                          args.masks)
    print(json.dumps(result, indent=2))
    out = ROOT / "reports/evaluation.json"
    report = json.loads(out.read_text()) if out.exists() else {}
    out.write_text(json.dumps(report | {"erasure": result}, indent=2) + "\n")


if __name__ == "__main__":
    main()

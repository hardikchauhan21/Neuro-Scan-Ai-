"""Does the heatmap point at the tumour? Compare it with the radiologists' outlines.

Both datasets ship segmentation masks. For every test scan with a tumour that the model
detects, this checks whether the hottest pixel falls inside the mask ("pointing game").
Two baselines give context: the image centre, and a random pixel (the mask's share of the area).

  python scripts/evaluate_gradcam.py --masks Datasets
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
from src.cam import class_activation  # noqa: E402
from src.dataset import EVAL_TRANSFORM, list_samples  # noqa: E402
from src.erasure import SIZE, find_masks, load_mask  # noqa: E402


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--masks", type=Path, default=ROOT / "Datasets")
    args = ap.parse_args()
    model = load_model(ROOT / "best_model.pth")

    rows = {"brain": [], "breast": []}
    for path, label, organ in list_samples(str(ROOT / "merged_dataset/test")):
        mask = load_mask(find_masks(path, args.masks)) if label == 1 else np.zeros(1, bool)
        if not mask.any():
            continue
        maps = model.features(EVAL_TRANSFORM(Image.open(path).convert("L"))[None])
        logits = model.classifier(torch.flatten(model.avgpool(maps), 1))
        if logits.argmax(1).item() != 1:
            continue
        cam = class_activation(model, maps, 1, (SIZE, SIZE))
        hit = mask[np.unravel_index(cam.argmax(), cam.shape)]
        rows[organ].append((hit, mask[SIZE // 2, SIZE // 2], mask.mean(), cam[mask].sum() / cam.sum()))

    result = {}
    for organ, r in rows.items():
        hits, centre, area, inside = np.array(r, dtype=float).T
        result[organ] = {
            "n": len(r),
            "hottest_pixel_in_tumor": round(float(hits.mean()), 4),
            "hottest_pixel_95ci": wilson_interval(int(hits.sum()), len(r)),
            "image_centre_in_tumor": round(float(centre.mean()), 4),
            "random_pixel_in_tumor": round(float(area.mean()), 4),
            "heat_inside_tumor": round(float(inside.mean()), 4),
        }
    print(json.dumps(result, indent=2))
    out = ROOT / "reports/evaluation.json"
    report = json.loads(out.read_text()) if out.exists() else {}
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report | {"gradcam": result}, indent=2) + "\n")


if __name__ == "__main__":
    main()

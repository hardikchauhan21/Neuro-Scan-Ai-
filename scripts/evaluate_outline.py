"""Test the outlining network and what it adds as a second opinion. Run after evaluate.py.

Adds two sections to reports/evaluation.json:
  outlines        how well they match the ones doctors drew (Dice: 1 is a perfect match)
  second_opinion  what changes when a scan also goes to a person because the networks disagree,
                  on real scans and on scans whose tumor was covered in the way kept for testing

  python scripts/evaluate_outline.py --masks Datasets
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
from metrics import compute_metrics  # noqa: E402
from models.efficientnet import load_model  # noqa: E402
from models.outliner import load_outliner  # noqa: E402
from scripts.train_counterfactual import donor_paths  # noqa: E402
from src.dataset import EVAL_TRANSFORM, list_samples  # noqa: E402
from src.erasure import erase, find_masks, grow, load_mask, load_scan  # noqa: E402
from src.outline import dice, to_mask  # noqa: E402
from src.settings import MODEL_PATH, OUTLINE_PATH, REVIEW_BELOW  # noqa: E402

ORGANS = ("brain", "breast")


@torch.inference_mode()
def look(main_network, outliner, scan):
    x = EVAL_TRANSFORM(Image.fromarray(scan))[None]
    logits, outline = outliner(x)
    p = torch.softmax(main_network(x), 1)[0, 1].item()
    drawn, heat = to_mask(outline[0])
    return {"p": p, "own_answer": logits.argmax(1).item(), "drawn": drawn, "heat": heat}


def share(values):
    return round(float(np.mean(values)), 4)


def outline_quality(rows):
    """On every test tumor, including the ones where nothing was drawn (Dice 0)."""
    tumors = [r for r in rows if r["label"] == 1 and r["truth"].any()]
    peaks = [r["truth"][np.unravel_index(r["heat"].argmax(), r["heat"].shape)] for r in tumors]
    scores = [dice(r["drawn"], r["truth"]) for r in tumors]
    return {"n": len(tumors), "mean_dice": share(scores), "median_dice": round(float(np.median(scores)), 4),
            "touches_the_tumor": share([(r["drawn"] & r["truth"]).any() for r in tumors]),
            "strongest_pixel_in_tumor": share(peaks),
            "drawn_on_healthy_scans": share([r["drawn"].any() for r in rows if r["label"] == 0])}


def review(rows, covered, second_opinion):
    def outcome(r):
        says_tumor = r["p"] > 0.5
        unsure = max(r["p"], 1 - r["p"]) < REVIEW_BELOW
        disagree = second_opinion and r["drawn"].any() != says_tumor
        return "review" if unsure or disagree else int(says_tumor)

    results = [(outcome(r), r["label"]) for r in rows]
    answered = [(o, y) for o, y in results if o != "review"]
    return {"answered": round(len(answered) / len(results), 4),
            "right_when_answered": share([o == y for o, y in answered]),
            "tumors_called_normal": sum(o == 0 and y == 1 for o, y in answered),
            "healthy_scans_sent_to_review": sum(o == "review" and y == 0 for o, y in results),
            "covered_tumor_still_called_tumor": share([outcome(r) == 1 for r in covered])}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--masks", type=Path, default=ROOT / "Datasets")
    args = ap.parse_args()
    main_network, outliner = load_model(MODEL_PATH), load_outliner(OUTLINE_PATH)
    test = list_samples(str(ROOT / "merged_dataset/test"))
    donors, rng = donor_paths([s for s in test if s[1] == 0]), np.random.default_rng(0)
    rows, covered = {o: [] for o in ORGANS}, {o: [] for o in ORGANS}
    for path, label, organ in test:
        scan = load_scan(path)
        truth = load_mask(find_masks(path, args.masks)) if label else np.zeros((224, 224), bool)
        rows[organ].append(look(main_network, outliner, scan) | {"label": label, "truth": truth})
        if truth.any():
            donor = load_scan(donors[organ][rng.integers(len(donors[organ]))])
            hidden = erase(scan, grow(truth), "shift", donor)
            if hidden is not None:
                covered[organ].append(look(main_network, outliner, hidden))
    result = {
        "outlines": {o: outline_quality(rows[o]) for o in ORGANS},
        "second_opinion": {o: {"test_scans": len(rows[o]), "covered_scans": len(covered[o]),
                               "before": review(rows[o], covered[o], False),
                               "with_second_opinion": review(rows[o], covered[o], True)} for o in ORGANS},
        "outliner_own_answer": {o: compute_metrics([r["label"] for r in rows[o]],
                                                   [r["own_answer"] for r in rows[o]]) for o in ORGANS},
    }
    print(json.dumps(result, indent=2))
    path = ROOT / "reports/evaluation.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | result, indent=2) + "\n")


if __name__ == "__main__":
    main()

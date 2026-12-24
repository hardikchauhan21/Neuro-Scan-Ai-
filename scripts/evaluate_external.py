"""Test the app on patients from other hospitals (see scripts/prepare_external.py).

  python scripts/evaluate_external.py --out reports/external.json

Intervals resample whole patients, because slices of one patient are not independent.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from models.efficientnet import load_model  # noqa: E402
from models.outliner import load_outliner  # noqa: E402
from src import settings  # noqa: E402
from src.erasure import erase, grow  # noqa: E402
from src.guard import ScanGuard  # noqa: E402
from src.outline import dice, to_mask  # noqa: E402

DATA = ROOT / "Datasets/external.npz"
GROUPS = {"brain, contrast": ("lgg-contrast",), "brain, FLAIR": ("lgg-flair",), "healthy brains": ("ixi",),
          "breast, benign lesion": ("busbra-benign",), "breast, cancer": ("busbra-malignant",)}


@torch.inference_mode()
def run(model, outliner, scans):
    """Tumor probability, features and drawn outline for every scan."""
    probs, features, masks = [], [], []
    for part in np.array_split(scans, max(1, len(scans) // 64)):
        x = torch.from_numpy(part.astype(np.float32))[:, None] / 127.5 - 1
        pooled = torch.flatten(model.avgpool(model.features(x)), 1)
        probs.append(torch.softmax(model.classifier(pooled), 1)[:, 1].numpy())
        features.append(pooled.numpy())
        masks.append(np.stack([to_mask(m)[0] for m in outliner(x)[1]]))
    return np.concatenate(probs), np.concatenate(features), np.concatenate(masks)


def interval(values, patients, repeats=1000):
    """95% interval of a mean, drawing whole patients."""
    names, where = np.unique(patients, return_inverse=True)
    total, count = np.bincount(where, values, len(names)), np.bincount(where, minlength=len(names))
    draws = np.random.default_rng(0).integers(len(names), size=(repeats, len(names)))
    means = total[draws].sum(1) / count[draws].sum(1)
    return [round(float(v), 4) for v in np.quantile(means, (0.025, 0.975))]


def share(values, patients):
    values = np.asarray(values, float)
    return {"share": round(float(values.mean()), 4), "interval": interval(values, patients),
            "scans": len(values), "patients": len(np.unique(patients))}


def covered_breast(scans, masks):
    """The breast scans with the lesion covered by tissue from beside it, which training never does."""
    pairs = [(i, erase(s, grow(m > 0), "shift")) for i, (s, m) in enumerate(zip(scans, masks, strict=True))]
    pairs = [(i, c) for i, c in pairs if c is not None]
    return np.array([i for i, _ in pairs]), np.stack([c for _, c in pairs])


def evaluate(model, outliner, guard, data, side):
    chosen = data["side"] == side
    scans, label, patient, source, truth = (
        data[k][chosen] for k in ("scan", "label", "patient", "source", "mask"))
    p, features, drawn = run(model, outliner, scans)
    accepted, said = guard.is_scan(features), p >= 0.5
    clear = (np.maximum(p, 1 - p) >= settings.REVIEW_BELOW) & (drawn.any((1, 2)) == said)
    out = {}
    for name, sources in GROUPS.items():
        here = np.isin(source, sources)
        if not here.any():
            continue
        result = {"accepted_by_guard": share(accepted[here], patient[here])}
        for kind, wanted in (("tumors found", 1), ("healthy scans cleared", 0)):
            rows = here & (label == wanted)
            if rows.any():
                result[kind] = share(said[rows] == wanted, patient[rows])
                result[f"{kind}, wrong and not sent to review"] = share(
                    (said[rows] != wanted) & clear[rows] & accepted[rows], patient[rows])
        if len(np.unique(label[here])) == 2:
            result["roc_auc"] = round(float(roc_auc_score(label[here], p[here])), 4)
        result["gets_a_clear_answer"] = round(float((clear & accepted)[here].mean()), 4)
        outlined = here & truth.any((1, 2))
        if outlined.any():
            scores = [dice(d, t > 0) for d, t in zip(drawn[outlined], truth[outlined], strict=True)]
            result["outline_dice"] = round(float(np.mean(scores)), 4)
        out[name] = result
    breast = np.flatnonzero(np.char.startswith(source, "busbra"))
    which, covered = covered_breast(scans[breast], truth[breast])
    p, _, _ = run(model, outliner, covered)
    out["breast, lesion covered"] = {"still says tumor": share(p >= 0.5, patient[breast][which])}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, default=settings.MODEL_PATH)
    ap.add_argument("--outliner", type=Path, default=settings.OUTLINE_PATH)
    ap.add_argument("--guard", type=Path, default=settings.GUARD_PATH)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    with np.load(DATA) as file:
        data = {k: file[k] for k in file.files}
    networks = load_model(args.model), load_outliner(args.outliner), ScanGuard.load(args.guard)
    result = {side: evaluate(*networks, data, side) for side in ("new site", "new patient")}
    print(json.dumps(result, indent=2))
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()

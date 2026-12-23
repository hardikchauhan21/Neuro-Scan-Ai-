"""Train a model that has to look at the tumour, using scans with the tumour covered up.

models/original_model.pth keeps saying "Tumor" after the tumour is covered, so it relies on something else
in the picture. This trains a new model from ImageNet weights on counterfactual examples:

  tumour scan                       -> Tumor
  same scan, tumour covered         -> Normal
  any scan, patch elsewhere covered -> label unchanged (so the edit itself means nothing)

Training covers patches in four ways (--methods). The fifth, "shift", is kept for testing: a model
that only learned to recognise the edits will fail it.

Training scans that nearly repeat a test scan are left out, so the whole test set is clean. The
number of epochs is fixed in advance and no choice is made on test results.

  python scripts/train_counterfactual.py --masks Datasets
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from metrics import compute_metrics, predict_all  # noqa: E402
from models.efficientnet import create_model, load_model  # noqa: E402
from scripts.check_leakage import MAX_DISTANCE, hashes, popcount  # noqa: E402
from scripts.evaluate_erasure import erasure_test  # noqa: E402
from src.cam import class_activation  # noqa: E402
from src.dataset import EVAL_TRANSFORM, TRAIN_TRANSFORM, TumorDataset, list_samples  # noqa: E402
from src.erasure import METHODS, erase, find_masks, grow, load_mask, load_scan, move_patch  # noqa: E402


def without_near_copies(train, test):
    """Training scans that do not nearly repeat any test scan."""
    test_codes = hashes(test)
    return [s for s, code in zip(train, hashes(train), strict=True)
            if popcount(test_codes ^ code).min() > MAX_DISTANCE]


def donor_paths(normals):
    return {o: [s[0] for s in normals if s[2] == o] for o in ("brain", "breast")}


class Counterfactuals(Dataset):
    """Each masked tumour scan gives three examples; each normal scan gives two."""

    def __init__(self, tumours, normals, masks_root, methods):
        self.methods = methods
        self.donors = donor_paths(normals)
        self.patches = [grow(load_mask(find_masks(s[0], masks_root))) for s in tumours]
        self.tumours, self.normals = tumours, normals
        self.items = [("tumour", i, v) for i in range(len(tumours)) for v in range(3)]
        self.items += [("normal", i, v) for i in range(len(normals)) for v in range(2)]

    def __len__(self):
        return len(self.items)

    def cover(self, scan, patch, organ, rng):
        method = self.methods[rng.integers(len(self.methods))]
        donor = load_scan(self.donors[organ][rng.integers(len(self.donors[organ]))])
        covered = erase(scan, patch, method, donor)
        return erase(scan, patch) if covered is None else covered

    def __getitem__(self, index):
        kind, i, view = self.items[index]
        rng = np.random.default_rng(int(torch.randint(2**31, (1,))))
        if kind == "tumour":
            (path, label, organ), patch = self.tumours[i], self.patches[i]
            scan = load_scan(path)
            if view == 1:
                scan, label = self.cover(scan, patch, organ, rng), 0
        else:
            path, label, organ = self.normals[i]
            scan = load_scan(path)
            patch = self.patches[rng.integers(len(self.patches))]
        if (kind, view) in (("tumour", 2), ("normal", 1)):
            moved = move_patch(scan, patch, rng, avoid=patch if kind == "tumour" else None)
            scan = scan if moved is None else self.cover(scan, moved, organ, rng)
        return TRAIN_TRANSFORM(Image.fromarray(scan)), label


def report(model, samples, masks_root, donors):
    loader = DataLoader(TumorDataset(samples=samples), batch_size=32)
    y_true, y_pred = map(np.asarray, predict_all(model, loader, "cpu"))
    organs = np.array([s[2] for s in samples])
    scores = {o: compute_metrics(y_true[organs == o], y_pred[organs == o]) for o in ("brain", "breast")}
    erasure = {m: erasure_test(model, samples, masks_root, m, donors=donors) for m in METHODS}
    return {"test": scores, "erasure": erasure, "heatmap": heatmap_hits(model, samples, masks_root)}


@torch.inference_mode()
def heatmap_hits(model, samples, masks_root):
    """Share of detected tumours where the hottest Grad-CAM pixel is inside the outline."""
    hits = {"brain": [], "breast": []}
    for path, label, organ in samples:
        mask = load_mask(find_masks(path, masks_root)) if label == 1 else np.zeros(1, bool)
        if not mask.any():
            continue
        maps = model.features(EVAL_TRANSFORM(Image.fromarray(load_scan(path)))[None])
        if model.classifier(torch.flatten(model.avgpool(maps), 1)).argmax(1).item() == 1:
            cam = class_activation(model, maps, 1, mask.shape)
            hits[organ].append(bool(mask[np.unravel_index(cam.argmax(), cam.shape)]))
    return {o: {"n": len(h), "hottest_pixel_in_tumor": round(float(np.mean(h)), 4)}
            for o, h in hits.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--masks", type=Path, default=ROOT / "Datasets")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=["telea", "ns", "mirror", "donor"])
    ap.add_argument("--report", type=Path, default=ROOT / "reports/counterfactual.json")
    ap.add_argument("--out", type=Path, default=ROOT / "best_model.pth")
    args = ap.parse_args()
    torch.manual_seed(0)

    test = list_samples(str(ROOT / "merged_dataset/test"))
    train = without_near_copies(list_samples(str(ROOT / "merged_dataset/train")), test)
    tumours = [s for s in train if s[1] == 1 and find_masks(s[0], args.masks)]
    normals = [s for s in train if s[1] == 0]
    print(f"{len(tumours)} tumour and {len(normals)} normal training scans", flush=True)

    donors = donor_paths([s for s in test if s[1] == 0])
    original = report(load_model(ROOT / "models/original_model.pth"), test, args.masks, donors)
    print("original", json.dumps(original), flush=True)

    model = create_model(pretrained=True)
    data = Counterfactuals(tumours, normals, args.masks, args.methods)
    loader = DataLoader(data, batch_size=32, shuffle=True, num_workers=1, drop_last=True)
    labels = np.array([int(k == "tumour" and v != 1) for k, _, v in data.items])
    weight = torch.tensor(len(labels) / (2 * np.bincount(labels)), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, 5e-4, total_steps=args.epochs * len(loader), pct_start=0.15)
    for epoch in range(1, args.epochs + 1):
        model.train()
        start, total = time.time(), 0.0
        for images, y in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(images), y)
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.item()
        torch.save(model.state_dict(), args.out)
        print(f"epoch {epoch}: loss {total / len(loader):.4f} ({time.time() - start:.0f}s)", flush=True)

    model.eval()
    trained = report(model, test, args.masks, donors)
    print("tuned", json.dumps(trained), flush=True)
    args.report.write_text(json.dumps({
        "training_scans": {"tumour": len(tumours), "normal": len(normals)},
        "test_scans": len(test), "epochs": args.epochs, "trained_on": args.methods,
        "original": original, "counterfactual": trained}, indent=2) + "\n")


if __name__ == "__main__":
    main()

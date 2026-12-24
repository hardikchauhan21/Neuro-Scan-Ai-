"""Train the network that also outlines the tumor (models/outliner.py).

It learns from the same counterfactual scans as scripts/train_counterfactual.py: tumors covered in four
ways, and healthy patches covered with the label unchanged. New here: every example also has a target
outline, which is empty when the tumor is covered. That tells the network where to look, not only what to say.

12% of the training scans are kept to check progress, with near-copies kept on one side.

  python scripts/train_outliner.py --masks Datasets
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.transforms import InterpolationMode, RandomResizedCrop
from torchvision.transforms import functional as T

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from models.outliner import Outliner  # noqa: E402
from scripts.check_leakage import MAX_DISTANCE, hashes, popcount  # noqa: E402
from scripts.train_counterfactual import Counterfactuals, without_near_copies  # noqa: E402
from src.dataset import EVAL_TRANSFORM, list_samples  # noqa: E402
from src.erasure import SIZE, find_masks, load_mask, load_scan, move_patch  # noqa: E402
from src.outline import dice, to_mask  # noqa: E402

COVER = ["telea", "ns", "mirror", "donor"]


def split_groups(samples, share, seed=0):
    """Hold out about `share` of the scans. Scans that nearly repeat each other stay together."""
    codes, parent = hashes(samples), list(range(len(samples)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, code in enumerate(codes):
        for j in np.flatnonzero(popcount(codes[i + 1:] ^ code) <= MAX_DISTANCE):
            parent[root(i + 1 + int(j))] = root(i)
    groups = np.array([root(i) for i in range(len(samples))])
    rng, held = np.random.default_rng(seed), set()
    count = 0
    for g in rng.permutation(np.unique(groups)):
        size = int((groups == g).sum())
        if count + size <= share * len(samples):
            held.add(int(g))
            count += size
    inside = np.array([g in held for g in groups])
    return ([s for s, h in zip(samples, inside, strict=True) if not h],
            [s for s, h in zip(samples, inside, strict=True) if h])


def augment(scan, outline):
    """The same flip, turn and crop for the scan and its outline."""
    image, mask = Image.fromarray(scan), Image.fromarray(outline.astype(np.uint8) * 255)
    if torch.rand(1) < 0.5:
        image, mask = T.hflip(image), T.hflip(mask)
    angle = float(torch.empty(1).uniform_(-15, 15))
    image, mask = T.rotate(image, angle, InterpolationMode.BILINEAR), T.rotate(mask, angle)
    box = RandomResizedCrop.get_params(image, (0.75, 1.0), (0.85, 1.18))
    image = T.resized_crop(image, *box, [SIZE, SIZE], InterpolationMode.BILINEAR)
    mask = T.resized_crop(mask, *box, [SIZE, SIZE], InterpolationMode.NEAREST)
    x = T.to_tensor(image)
    low, high = 0.75, 1.3
    x = (x ** float(torch.empty(1).uniform_(low, high))) * float(torch.empty(1).uniform_(0.85, 1.15))
    if torch.rand(1) < 0.2:
        x = T.gaussian_blur(x, 5, [float(torch.empty(1).uniform_(0.3, 1.2))])
    target = F.adaptive_avg_pool2d(T.to_tensor(mask), 56)[0]
    return (x.clamp(0, 1) - 0.5) / 0.5, target


class OutlinedCounterfactuals(Counterfactuals):
    """Two examples of each tumor scan with the tumor (one with a healthy patch covered), one without."""

    def __init__(self, tumors, normals, masks_root, methods):
        super().__init__(tumors, normals, masks_root, methods)
        self.outlines = [load_mask(find_masks(s[0], masks_root)) for s in tumors]

    def __getitem__(self, index):
        kind, i, view = self.items[index]
        rng = np.random.default_rng(int(torch.randint(2**31, (1,))))
        outline = np.zeros((SIZE, SIZE), bool)
        if kind == "tumour":
            (path, label, organ), patch = self.tumours[i], self.patches[i]
            scan = load_scan(path)
            if view == 1:
                scan, label = self.cover(scan, patch, organ, rng), 0
            else:
                outline = self.outlines[i]
        else:
            path, label, organ = self.normals[i]
            scan, patch = load_scan(path), self.patches[rng.integers(len(self.patches))]
        if (kind, view) in (("tumour", 2), ("normal", 1)):
            moved = move_patch(scan, patch, rng, avoid=patch if kind == "tumour" else None)
            scan = scan if moved is None else self.cover(scan, moved, organ, rng)
        x, target = augment(scan, outline)
        return x, label, target


def outline_loss(logits, target):
    """Cross-entropy per pixel, plus Dice loss, which does not mind that most pixels are background."""
    pixels = F.binary_cross_entropy_with_logits(logits, target)
    p = torch.sigmoid(logits)
    overlap = (p * target).sum((1, 2))
    has_tumor = target.sum((1, 2)) > 0
    dice = 1 - (2 * overlap + 1) / (p.sum((1, 2)) + target.sum((1, 2)) + 1)
    return pixels * 2 + (dice * has_tumor).sum() / has_tumor.sum().clamp_min(1)


@torch.inference_mode()
def validation_dice(model, samples, masks_root):
    scores = []
    for path, label, _ in samples:
        if label == 1:
            _, outline = model(EVAL_TRANSFORM(Image.fromarray(load_scan(path)))[None])
            scores.append(dice(to_mask(outline[0])[0], load_mask(find_masks(path, masks_root))))
    return round(float(np.mean(scores)), 4)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--masks", type=Path, default=ROOT / "Datasets")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--out", type=Path, default=ROOT / "outline_model.pth")
    args = ap.parse_args()
    torch.manual_seed(0)

    test = list_samples(str(ROOT / "merged_dataset/test"))
    pool = without_near_copies(list_samples(str(ROOT / "merged_dataset/train")), test)
    pool = [s for s in pool if s[1] == 0 or find_masks(s[0], args.masks)]
    train, val = split_groups(pool, 0.12)
    tumors, normals = [s for s in train if s[1] == 1], [s for s in train if s[1] == 0]
    print(f"{len(tumors)} tumor and {len(normals)} normal scans to train, {len(val)} to validate", flush=True)

    model = Outliner(pretrained=True).to(memory_format=torch.channels_last)
    data = OutlinedCounterfactuals(tumors, normals, args.masks, COVER)
    loader = DataLoader(data, batch_size=32, shuffle=True, num_workers=2, drop_last=True)
    labels = np.array([int(k == "tumour" and v != 1) for k, _, v in data.items])
    weight = torch.tensor(len(labels) / (2 * np.bincount(labels)), dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=1e-2, fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, 6e-4, total_steps=args.epochs * len(loader), pct_start=0.15)
    for epoch in range(1, args.epochs + 1):
        model.train()
        start, total = time.time(), np.zeros(2)
        for step, (images, y, target) in enumerate(loader, 1):
            with torch.autocast("cpu", dtype=torch.bfloat16):
                logits, outline = model(images.to(memory_format=torch.channels_last))
            by_class = F.cross_entropy(logits.float(), y, weight)
            by_pixel = outline_loss(outline.float(), target)
            (by_class + by_pixel).backward()
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            total += (by_class.item(), by_pixel.item())
            if step % 50 == 0:
                print(f"  {step}/{len(loader)} {total / step} {time.time() - start:.0f}s", flush=True)
        torch.save(model.state_dict(), args.out)
        print(f"epoch {epoch}: loss {total / len(loader)} ({time.time() - start:.0f}s)", flush=True)

    model.eval()
    result = {"training_scans": len(train), "validation_scans": len(val), "epochs": args.epochs,
              "covered_by": COVER, "validation_dice": validation_dice(model, val, args.masks)}
    print(json.dumps(result, indent=2))
    (ROOT / "reports/outline_training.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()

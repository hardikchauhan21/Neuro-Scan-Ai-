"""Continue training both networks with scans from more hospitals and scanners.

The first version learned from one brain and one breast collection. On patients from other hospitals it
missed most tumors (reports/external_before.json). This adds the "train" side of Datasets/external.npz and
stronger changes of brightness, contrast, sharpness and noise, so that the look of one scanner matters less.

Every tumor scan is used twice per epoch: as it is, and with the tumor covered and labelled "normal".
That matters most for BUS-BRA, where every scan has a lesion. Without covered copies, the network could
learn "this scanner means tumor".

  python scripts/train_multisite.py main && python scripts/train_multisite.py outline
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from models.efficientnet import load_model  # noqa: E402
from models.outliner import load_outliner  # noqa: E402
from scripts.evaluate_external import DATA  # noqa: E402
from scripts.train_counterfactual import without_near_copies  # noqa: E402
from scripts.train_outliner import COVER, augment, outline_loss  # noqa: E402
from src.dataset import list_samples  # noqa: E402
from src.erasure import SIZE, erase, find_masks, grow, load_mask, load_scan, move_patch  # noqa: E402


def collect(masks_root):
    """(scan, outline, label, organ) from the first collections and from the new hospitals."""
    test = list_samples(str(ROOT / "merged_dataset/test"))
    rows = []
    for path, label, organ in without_near_copies(list_samples(str(ROOT / "merged_dataset/train")), test):
        masks = find_masks(path, masks_root) if label else []
        if label == 0 or masks:
            rows.append((load_scan(path), load_mask(masks), label, organ))
    first = len(rows)
    with np.load(DATA) as file:
        keep = file["side"] == "train"
        columns = [file[k][keep] for k in ("scan", "mask", "label", "source")]
    rows += [(s, m > 0, int(y), "breast" if o.startswith("busbra") else "brain")
             for s, m, y, o in zip(*columns, strict=True)]
    print(f"{first} scans from the first collections, {len(rows) - first} from new hospitals", flush=True)
    return rows


class MultiSite(Dataset):
    def __init__(self, rows):
        self.rows = rows
        self.items = [(i, hide) for i, r in enumerate(rows) for hide in ((False, True) if r[2] else (False,))]
        self.patches = {o: [grow(r[1]) for r in rows if r[2] and r[3] == o] for o in ("brain", "breast")}
        self.donors = {o: [r[0] for r in rows if not r[2] and r[3] == o] for o in ("brain", "breast")}

    def __len__(self):
        return len(self.items)

    def cover(self, scan, patch, organ, rng):
        donor = self.donors[organ][rng.integers(len(self.donors[organ]))]
        covered = erase(scan, patch, COVER[rng.integers(len(COVER))], donor)
        return erase(scan, patch) if covered is None else covered

    def __getitem__(self, index):
        i, hide = self.items[index]
        scan, outline, label, organ = self.rows[i]
        rng = np.random.default_rng(int(torch.randint(2**31, (1,))))
        if hide:
            scan, outline, label = self.cover(scan, grow(outline), organ, rng), np.zeros_like(outline), 0
        elif rng.random() < 0.4:  # cover something healthy, so that the edit itself means nothing
            patch = self.patches[organ][rng.integers(len(self.patches[organ]))]
            moved = move_patch(scan, patch, rng, avoid=grow(outline) if label else None)
            scan = scan if moved is None else self.cover(scan, moved, organ, rng)
        x, target = augment(scan, outline)
        return scanner(x), label, target


def scanner(x):
    """Another scanner: different contrast curve, speckle noise and resolution. x is in -1..1."""
    x = (x + 1) / 2
    if torch.rand(1) < 0.5:
        x = x ** float(torch.empty(1).uniform_(0.6, 1.6))
    if torch.rand(1) < 0.3:
        x = x + torch.randn_like(x) * float(torch.empty(1).uniform_(0.01, 0.05)) * (x > 0.02)
    if torch.rand(1) < 0.3:
        side = int(torch.randint(SIZE // 2, SIZE, (1,)))
        x = F.interpolate(F.interpolate(x[None], (side, side), mode="area"), (SIZE, SIZE), mode="bilinear")[0]
    return x.clamp(0, 1) * 2 - 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("network", choices=["main", "outline"])
    ap.add_argument("--masks", type=Path, default=ROOT / "Datasets")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=4e-4)
    args = ap.parse_args()
    torch.manual_seed(0)
    torch.set_flush_denormal(True)  # tiny numbers are slow on a CPU
    outlining = args.network == "outline"
    path = ROOT / ("outline_model.pth" if outlining else "best_model.pth")
    model = (load_outliner if outlining else load_model)(path).to(memory_format=torch.channels_last)
    data = MultiSite(collect(args.masks))
    loader = DataLoader(data, batch_size=32, shuffle=True, num_workers=1, drop_last=True)
    labels = np.array([int(data.rows[i][2] and not hide) for i, hide in data.items])
    weight = torch.tensor(len(labels) / (2 * np.bincount(labels)), dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2, fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, args.lr, total_steps=args.epochs * len(loader), pct_start=0.15)
    for epoch in range(1, args.epochs + 1):
        model.train()
        start, total = time.time(), 0.0
        for step, (images, y, target) in enumerate(loader, 1):
            out = model(images.to(memory_format=torch.channels_last))
            if outlining:
                loss = F.cross_entropy(out[0], y, weight) + outline_loss(out[1], target)
            else:
                loss = F.cross_entropy(out, y, weight)
            loss.backward()
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            total += loss.item()
            if step % 50 == 0:
                print(f"  {step}/{len(loader)} {total / step:.4f} {time.time() - start:.0f}s", flush=True)
        torch.save(model.state_dict(), path.with_suffix(".new.pth"))
        print(f"epoch {epoch}: loss {total / len(loader):.4f} ({time.time() - start:.0f}s)", flush=True)
    path.with_suffix(".new.pth").replace(path)


if __name__ == "__main__":
    main()

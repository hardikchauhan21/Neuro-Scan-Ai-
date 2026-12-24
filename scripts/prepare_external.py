"""Collect scans from other places, with patient numbers, into Datasets/external.npz.

  lgg     TCGA lower-grade glioma: 110 patients from 5 hospitals, slices with and without tumor (MRI)
  ixi     healthy adults from London, skull removed (MRI)
  busbra  BUS-BRA: 1,064 patients from Brazil and 4 scanners, every image shows a lesion (ultrasound)

BRISC and BUSI, which the first model was trained on, have no patient numbers. These do. Every patient
gets one side:

  train     may be used for training
  new patient   from a hospital or scanner that is also in training
  new site      from a hospital or scanner that is never used in training

  python scripts/prepare_external.py --lgg DIR --ixi DIR --busbra DIR
"""
import argparse
import io
import re
import zlib
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from PIL import Image

SIZE = 224
# Hospitals (TCGA codes) and ultrasound scanners that training never sees.
NEW_SITES = {"CS", "FG", "EZ", "GE Logiq 5 @10-12MHz", "Toshiba Aplio 300 @12-14 MHz"}
OUT = Path(__file__).resolve().parent.parent / "Datasets/external.npz"


def small(plane, how=Image.BILINEAR):
    return np.asarray(Image.fromarray(plane).resize((SIZE, SIZE), how))


def stretch(plane):
    plane = plane.astype(np.float32)
    low, high = np.percentile(plane, (0.5, 99.5))
    return (np.clip((plane - low) / max(high - low, 1e-6), 0, 1) * 255).astype(np.uint8)


def lgg(folder):
    """Contrast-enhanced and FLAIR slices with enough brain in them. Tiny tumor edges are skipped."""
    for case in sorted(p for p in folder.iterdir() if p.is_dir()):
        masks = sorted(case.glob("*_mask.tif"), key=lambda p: int(re.search(r"_(\d+)_mask", p.name)[1]))
        for number, mask_file in enumerate(masks):
            mask = np.asarray(Image.open(mask_file)) > 127
            picture = np.asarray(Image.open(str(mask_file).replace("_mask.tif", ".tif")))
            # Channels: before contrast, FLAIR, after contrast. A missing one is a copy of FLAIR.
            flair, contrast = picture[..., 1], picture[..., 2]
            share = mask.mean()
            if (flair > 25).mean() < 0.2 or 0 < share < 0.003 or number % 2:
                continue
            for kind, plane in (("contrast", contrast), ("flair", flair)):
                if kind == "contrast" and np.array_equal(contrast, flair):
                    continue
                yield (f"lgg-{kind}", case.name, case.name.split("_")[1], int(mask.any()),
                       small(stretch(plane)), small(mask.astype(np.uint8), Image.NEAREST))


def side_of(patient, site):
    if site in NEW_SITES:
        return "new site"
    return "new patient" if zlib.crc32(patient.encode()) % 4 == 0 else "train"


def ixi(folder):
    for file in sorted(folder.glob("*.nii.gz")):
        volume = np.asarray(nib.load(file).dataobj, dtype=np.float32)
        for share in (0.4, 0.5, 0.6, 0.7):
            yield ("ixi", "ixi-" + file.name.split(".")[0], "IXI", 0,
                   small(square(stretch(np.rot90(volume[:, :, int(volume.shape[2] * share)])))), None)


def square(plane):
    side = max(plane.shape)
    out = np.zeros((side, side), np.uint8)
    top, left = (side - plane.shape[0]) // 2, (side - plane.shape[1]) // 2
    out[top:top + plane.shape[0], left:left + plane.shape[1]] = plane
    return out


def busbra(folder):
    for file in sorted(folder.glob("*.parquet")):
        for row in pd.read_parquet(file).itertuples():
            picture, mask = (np.asarray(Image.open(io.BytesIO(x["bytes"])).convert("L"))
                             for x in (row.image, row.tumor_mask))
            yield ("busbra-" + ("malignant" if row.pathology else "benign"), f"bra-{row.patient}",
                   row.device, 1, small(picture), small((mask > 0).astype(np.uint8), Image.NEAREST))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lgg", type=Path, required=True)
    ap.add_argument("--ixi", type=Path, required=True)
    ap.add_argument("--busbra", type=Path, required=True)
    args = ap.parse_args()
    rows = [*lgg(args.lgg), *ixi(args.ixi), *busbra(args.busbra)]
    blank = np.zeros((SIZE, SIZE), np.uint8)
    source, patient, site, label = zip(*(r[:4] for r in rows), strict=True)
    side = [side_of(p, s) for p, s in zip(patient, site, strict=True)]
    np.savez_compressed(
        OUT, source=source, patient=patient, site=site, label=label, side=side,
        scan=np.stack([r[4] for r in rows]),
        mask=np.stack([blank if r[5] is None else r[5] for r in rows]))
    table = pd.DataFrame({"source": source, "patient": patient, "tumor": label, "side": side})
    print(table.groupby(["source", "side", "tumor"]).patient.agg(["size", "nunique"]))


if __name__ == "__main__":
    main()

"""Find test scans that are near-duplicates of training scans (data leakage).

The public datasets have no patient IDs, so the same patient's slices, or the same image
saved twice, can sit in both train and test. A model that has seen a near-copy in training
gets an easy answer at test time, which inflates the score.

Method: a 64-bit difference hash (dHash) per image. Visually near-identical images have
hashes that differ in only a few bits, so any test image within MAX_DISTANCE bits of a
training image is flagged as a leak.

Outputs (in merged_dataset/):
  leakage_report.json   counts per organ and class, plus every flagged pair
  clean_test.txt        test images with no near-duplicate in train (used by evaluate.py --clean)

Run:  python scripts/check_leakage.py
"""
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.dataset import list_samples  # noqa: E402

ROOT = "merged_dataset"
MAX_DISTANCE = 6          # bits out of 64; 0 = identical
HASH_SIZE = 8


def dhash(path):
    """Difference hash: compare each pixel with its right neighbour on a 9x8 thumbnail."""
    img = Image.open(path).convert("L").resize((HASH_SIZE + 1, HASH_SIZE), Image.LANCZOS)
    px = np.asarray(img, dtype=np.int16)
    bits = (px[:, 1:] > px[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hashes(samples):
    return np.array([dhash(s[0]) for s in samples], dtype=np.uint64)


def popcount(x):
    """Number of set bits per element of a uint64 array."""
    x = x.copy()
    count = np.zeros(x.shape, dtype=np.int64)
    while np.any(x):
        count += (x & np.uint64(1)).astype(np.int64)
        x >>= np.uint64(1)
    return count


def main():
    train = list_samples(os.path.join(ROOT, "train"))
    test = list_samples(os.path.join(ROOT, "test"))
    print(f"Hashing {len(train)} train and {len(test)} test images...")
    h_train, h_test = hashes(train), hashes(test)

    leaks, clean = [], []
    for i, (path, label, organ) in enumerate(test):
        dist = popcount(np.bitwise_xor(h_train, h_test[i]))
        j = int(np.argmin(dist))
        if dist[j] <= MAX_DISTANCE:
            leaks.append({"test": path, "train": train[j][0], "bits_different": int(dist[j]),
                          "organ": organ, "label": label, "same_label": train[j][1] == label})
        else:
            clean.append(path)

    summary = {}
    for organ in ("brain", "breast"):
        for label, name in ((0, "normal"), (1, "tumor")):
            total = sum(1 for s in test if s[2] == organ and s[1] == label)
            leaked = sum(1 for x in leaks if x["organ"] == organ and x["label"] == label)
            if total:
                summary[f"{organ}_{name}"] = {"test": total, "near_duplicates": leaked}

    report = {"max_distance_bits": MAX_DISTANCE, "test_total": len(test), "leaked": len(leaks),
              "leaked_share": round(len(leaks) / max(len(test), 1), 4),
              "leaks_with_different_label": sum(not x["same_label"] for x in leaks),
              "by_group": summary, "pairs": leaks}
    with open(os.path.join(ROOT, "leakage_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    with open(os.path.join(ROOT, "clean_test.txt"), "w") as f:
        f.write("\n".join(clean))

    print(f"Near-duplicates of a training image: {len(leaks)} of {len(test)} test scans "
          f"({100 * report['leaked_share']:.1f}%)")
    for group, v in summary.items():
        print(f"  {group:<14} {v['near_duplicates']:>4} of {v['test']}")
    print(f"Clean test set: {len(clean)} scans -> {ROOT}/clean_test.txt")
    print("Next: python evaluate.py --clean")


if __name__ == "__main__":
    main()

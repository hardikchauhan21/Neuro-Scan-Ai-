"""Give the served model the same test as the two earlier ones: accuracy, covered tumors, heatmap.

Adds "multisite" to reports/counterfactual.json. Run it after scripts/train_multisite.py.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from models.efficientnet import load_model  # noqa: E402
from scripts.train_counterfactual import donor_paths, report  # noqa: E402
from src.dataset import list_samples  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--masks", type=Path, default=ROOT / "Datasets")
    args = ap.parse_args()
    test = list_samples(str(ROOT / "merged_dataset/test"))
    donors = donor_paths([s for s in test if s[1] == 0])
    result = report(load_model(ROOT / "best_model.pth"), test, args.masks, donors)
    print(json.dumps(result, indent=2))
    path = ROOT / "reports/counterfactual.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"multisite": result}, indent=2) + "\n")


if __name__ == "__main__":
    main()

"""Analyse one scan from the command line:  python predict.py --image scan.png"""
import argparse
from pathlib import Path

from src.inference import Predictor, ScanError, read_scan


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--heatmap", type=Path, help="save the Grad-CAM overlay here")
    ap.add_argument("--outline", type=Path, help="save the scan with the suspected tumor outlined here")
    args = ap.parse_args()
    try:
        result = Predictor().analyse(read_scan(args.image.read_bytes(), args.image.name))
    except (ScanError, OSError) as error:
        raise SystemExit(f"Could not analyse the scan: {error}") from error
    print(f"{result.prediction} ({result.confidence:.1%} confidence, {result.organ})")
    if result.needs_review:
        print("Low confidence: needs review.")
    if args.heatmap:
        result.heatmap.save(args.heatmap)
    if args.outline and result.outline:
        result.outline.save(args.outline)
    elif args.outline:
        print("No tumor was outlined, so no outline was saved.")


if __name__ == "__main__":
    main()

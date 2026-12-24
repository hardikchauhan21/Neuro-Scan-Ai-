"""Settings shared by the API and the evaluation, with environment overrides."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(os.environ.get("MODEL_PATH", ROOT / "best_model.pth"))
OUTLINE_PATH = Path(os.environ.get("OUTLINE_PATH", ROOT / "outline_model.pth"))
GUARD_PATH = Path(os.environ.get("GUARD_PATH", ROOT / "guard.npz"))
REPORT_PATH = Path(os.environ.get("REPORT_PATH", ROOT / "reports/evaluation.json"))

# Only these browser origins may call the API from another host.
ALLOWED_ORIGINS = os.environ.get(
    "ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
).split(",")

# Predictions less confident than this are marked "needs review".
REVIEW_BELOW = float(os.environ.get("REVIEW_BELOW", "0.9"))

MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_PIXELS = 40_000_000  # refuses small files that decompress into huge images
MAX_VOXELS = 200_000_000
MIN_SIDE = 32
WEB_DIR = Path(os.environ.get("WEB_DIR", ROOT / "frontend/dist"))

"""The maths the results rest on: Grad-CAM, the guard, intervals and erasing."""
import math

import numpy as np
import pytest
import torch
from PIL import Image

from metrics import compute_metrics, wilson_interval
from src.cam import class_activation, overlay
from src.erasure import METHODS, erase, find_masks, grow, load_scan, move_patch
from src.guard import ScanGuard
from src.settings import MODEL_PATH


def test_heatmap_matches_the_reference_grad_cam(predictor):
    pytorch_grad_cam = pytest.importorskip("pytorch_grad_cam")
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    from models.efficientnet import load_model
    model = load_model(MODEL_PATH)
    x = torch.randn(1, 1, 224, 224, generator=torch.Generator().manual_seed(0))
    for label in (0, 1):
        reference = pytorch_grad_cam.GradCAM(model=model, target_layers=[model.features[-1]])(
            input_tensor=x, targets=[ClassifierOutputTarget(label)])[0]
        with torch.inference_mode():
            ours = class_activation(model, model.features(x), label, (224, 224))
        assert np.abs(ours - reference).max() < 0.02


def test_overlay_is_red_where_the_heat_is():
    heat = np.zeros((224, 224), np.float32)
    heat[:, 112:] = 1
    picture = np.asarray(overlay(Image.new("L", (50, 50), 100), heat)).astype(int)
    assert picture[0, 200, 0] > picture[0, 200, 2]
    assert picture[0, 10, 2] > picture[0, 10, 0]


def test_guard_accepts_what_it_learned_and_refuses_the_rest(tmp_path):
    rng = np.random.default_rng(0)
    basis = rng.normal(size=(5, 1280))
    organs = np.repeat(["brain", "breast"], 100)
    known = rng.normal(size=(200, 5)) @ basis + np.where(organs == "brain", 6, -6)[:, None] * basis[0]
    known += rng.normal(scale=0.01, size=known.shape)
    guard = ScanGuard.fit(known, organs, known, n_components=5)
    guard.save(tmp_path / "guard.npz")
    guard = ScanGuard.load(tmp_path / "guard.npz")
    assert guard.is_scan(known).mean() > 0.97
    assert not guard.is_scan(rng.normal(size=(50, 1280))).any()
    assert guard.organ(known) == list(organs)


def test_wilson_interval():
    assert wilson_interval(50, 100) == [0.4038, 0.5962]  # textbook value
    assert wilson_interval(10, 10)[1] == 1.0
    assert wilson_interval(10, 10)[0] < 0.75


def test_metrics_show_when_accuracy_is_only_the_baseline():
    m = compute_metrics([1] * 9 + [0], [1] * 10)
    assert m["accuracy"] == m["baseline_accuracy"] == 0.9
    assert m["balanced_accuracy"] == 0.5


def test_erasing_removes_the_bright_patch_only():
    scan = np.full((224, 224), 90, np.uint8)
    mask = np.zeros((224, 224), bool)
    mask[100:120, 100:120] = True
    scan[mask] = 250
    patch = grow(mask)
    erased = erase(scan, patch)
    assert erased[mask].max() < 100
    assert (erased[patch == 0] == scan[patch == 0]).all()
    moved = move_patch(scan, patch, np.random.default_rng(0), avoid=patch)
    assert moved.sum() == patch.sum()
    assert not (moved & patch).any()


@pytest.mark.parametrize("method", METHODS)
def test_every_way_of_covering_a_tumour_hides_it(method):
    rng = np.random.default_rng(0)
    scan, donor = rng.integers(80, 100, (2, 224, 224)).astype(np.uint8)
    mask = np.zeros((224, 224), bool)
    mask[100:120, 40:60] = True
    scan[mask] = 250
    patch = grow(mask)
    covered = erase(scan, patch, method, donor)
    assert covered[mask].max() < 130
    assert (covered[:80] == scan[:80]).all()


def test_mirroring_is_skipped_when_both_sides_hold_tumour():
    patch = np.zeros((224, 224), np.uint8)
    patch[100:120, 100:124] = 1  # crosses the midline
    assert erase(np.full((224, 224), 90, np.uint8), patch, "mirror") is None


def test_near_copies_of_test_scans_are_left_out_of_training(tmp_path):
    from scripts.train_counterfactual import without_near_copies
    rng = np.random.default_rng(0)
    samples = []
    for name in ("test", "same", "other"):
        pixels = rng.integers(0, 255, (9, 9), np.uint8)
        path = tmp_path / f"{name}.png"
        source = samples[0][0] if name == "same" else None
        image = Image.open(source) if source else Image.fromarray(pixels).resize((224, 224))
        image.save(path)
        samples.append((str(path), 1, "brain"))
    assert without_near_copies(samples[1:], samples[:1]) == samples[2:]


def test_masks_are_found_under_their_original_names(tmp_path):
    folder = tmp_path / "Dataset_BUSI_with_GT/benign"
    folder.mkdir(parents=True)
    for name in ("benign (4)_mask.png", "benign (4)_mask_1.png"):
        Image.new("L", (10, 10)).save(folder / name)
    scan = tmp_path / "merged/test/breast/tumor/breast_benign (4).png"
    scan.parent.mkdir(parents=True)
    Image.new("L", (300, 200)).save(scan)
    assert len(find_masks(scan, tmp_path)) == 2
    assert load_scan(scan).shape == (224, 224)
    assert not math.isnan(load_scan(scan).mean())

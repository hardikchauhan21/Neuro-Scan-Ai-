"""The outside test only means something if its patients and hospitals never reach training."""
import numpy as np
import pytest
import torch

pytest.importorskip("nibabel")

from scripts.evaluate_external import covered_breast, interval  # noqa: E402
from scripts.prepare_external import NEW_SITES, side_of, square, stretch  # noqa: E402
from scripts.train_multisite import scanner  # noqa: E402


def test_every_patient_gets_one_side_and_new_sites_never_train():
    patients = [f"bra-{n}" for n in range(400)]
    sides = [side_of(p, "TOSHIBA") for p in patients]
    assert sides == [side_of(p, "TOSHIBA") for p in patients]
    assert 0.18 < sides.count("new patient") / len(sides) < 0.32
    assert {side_of(p, site) for p in patients for site in NEW_SITES} == {"new site"}


def test_interval_counts_patients_and_not_slices():
    truth = np.repeat([0.0, 1.0] * 10, 50)
    one_patient_per_slice = interval(truth, np.arange(1000))
    fifty_slices_each = interval(truth, np.repeat(np.arange(20), 50))
    width = lambda i: i[1] - i[0]  # noqa: E731
    assert width(fifty_slices_each) > 4 * width(one_patient_per_slice)


def test_planes_become_square_8_bit_pictures():
    plane = np.random.default_rng(0).normal(500, 100, (40, 30))
    picture = square(stretch(plane))
    assert picture.shape == (40, 40) and picture.dtype == np.uint8
    assert picture[:, :5].max() == 0 and picture.max() == 255


def test_scanner_changes_keep_shape_and_range():
    torch.manual_seed(0)
    x = torch.rand(1, 224, 224) * 2 - 1
    for _ in range(20):
        y = scanner(x)
        assert y.shape == x.shape and y.min() >= -1 and y.max() <= 1


def test_covering_a_lesion_leaves_the_rest_alone():
    scan = np.random.default_rng(0).integers(1, 255, (1, 224, 224), np.uint8)
    mask = np.zeros_like(scan)
    mask[0, 100:120, 100:120] = 1
    which, covered = covered_breast(scan, mask)
    assert which.tolist() == [0]
    changed = covered[0] != scan[0]
    assert changed[100:120, 100:120].mean() > 0.9
    assert not changed[:60].any()

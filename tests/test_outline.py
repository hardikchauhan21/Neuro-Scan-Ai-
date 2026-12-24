"""The second network: training data, loss and drawing."""
import numpy as np
import torch
from PIL import Image

from models.outliner import Outliner
from scripts.train_outliner import augment, outline_loss, split_groups
from src.outline import dice, draw, to_mask


def test_outline_is_drawn_where_the_scores_are_high():
    scores = torch.full((56, 56), -5.0)
    scores[10:20, 30:44] = 5
    scores[50, 50] = 5  # a speck
    mask, heat = to_mask(scores)
    assert mask[60, 150] and not mask[60, 20]
    assert not mask[195:210, 195:210].any()  # specks are not drawn
    assert heat.max() > 0.9
    picture = np.asarray(draw(Image.new("L", (300, 200), 80), mask)).astype(int)
    assert picture.shape == (448, 448, 3)
    assert (picture[..., 0] - picture[..., 2]).max() > 150  # a yellow line
    assert (picture[120] == 80).all(1).mean() > 0.9  # the scan itself is untouched


def test_dice():
    a, b = np.zeros((4, 4), bool), np.zeros((4, 4), bool)
    a[:2], b[1:3] = True, True
    assert dice(a, a) == 1 and dice(a, b) == 0.5 and dice(a, ~a) == 0


def test_network_gives_an_answer_and_an_outline():
    logits, outline = Outliner().eval()(torch.zeros(2, 1, 224, 224))
    assert logits.shape == (2, 2) and outline.shape == (2, 56, 56)


def test_scan_and_outline_are_moved_together():
    torch.manual_seed(0)
    mask = np.zeros((224, 224), bool)
    mask[60:120, 80:150] = True
    for _ in range(10):
        x, target = augment(np.where(mask, 220, 20).astype(np.uint8), mask)
        bright = torch.nn.functional.adaptive_avg_pool2d(x, 56)[0] > 0
        assert ((target > 0.5) == bright).float().mean() > 0.97


def test_outline_loss_prefers_the_right_answer():
    target = torch.zeros(2, 56, 56)
    target[0, 5:20, 5:20] = 1  # the second scan has no tumor
    right, wrong = (target * 2 - 1) * 8, (1 - target * 2) * 8
    assert outline_loss(right, target) < 0.05 < 1 < outline_loss(wrong, target)


def test_near_copies_stay_on_one_side_of_the_split(tmp_path):
    rng, samples = np.random.default_rng(0), []
    for i in range(20):
        image = Image.fromarray(rng.integers(0, 255, (9, 9), np.uint8)).resize((64, 64))
        for copy in range(2):
            path = tmp_path / f"{i}_{copy}.png"
            image.save(path)
            samples.append((str(path), 1, "brain"))
    train, val = split_groups(samples, 0.3)
    assert val and len(train) + len(val) == 40
    assert not {s[0].split("_")[-2] for s in train} & {s[0].split("_")[-2] for s in val}

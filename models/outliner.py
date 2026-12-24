"""A second network that outlines the tumor.

It starts from the same EfficientNet-B0. A small decoder (a feature pyramid) merges its coarse, meaningful
feature maps with its fine, detailed ones and predicts for every pixel whether it belongs to a tumor.

It also learns the plain Normal/Tumor answer, which the app does not use: it misses more brain
tumors than the main network does (scripts/evaluate_outline.py).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.efficientnet import create_model

LEVELS = {2: 24, 3: 40, 5: 112, 8: 1280}  # encoder stage -> channels, at 1/4, 1/8, 1/16 and 1/32 size
WIDTH = 64


class Outliner(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        base = create_model(pretrained)
        self.features, self.avgpool, self.classifier = base.features, base.avgpool, base.classifier
        self.lateral = nn.ModuleDict({str(s): nn.Conv2d(c, WIDTH, 1) for s, c in LEVELS.items()})
        self.smooth = nn.ModuleDict({str(s): nn.Sequential(
            nn.Conv2d(WIDTH, WIDTH, 3, padding=1, bias=False), nn.BatchNorm2d(WIDTH), nn.SiLU())
            for s in LEVELS if s != 8})
        self.outline = nn.Conv2d(WIDTH, 1, 1)
        nn.init.constant_(self.outline.bias, -3.0)  # most pixels are not tumor

    def forward(self, x):
        """(Normal and Tumor logits, 56 x 56 outline logits)"""
        kept = {}
        for i, stage in enumerate(self.features):
            x = stage(x)
            if i in LEVELS:
                kept[i] = x
        pooled = torch.flatten(self.avgpool(x), 1)
        y = self.lateral["8"](x)
        for s in (5, 3, 2):
            y = F.interpolate(y, size=kept[s].shape[-2:], mode="nearest") + self.lateral[str(s)](kept[s])
            y = self.smooth[str(s)](y)
        return self.classifier(pooled), self.outline(y)[:, 0]


def load_outliner(path, device="cpu"):
    model = Outliner()
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.to(device).eval()

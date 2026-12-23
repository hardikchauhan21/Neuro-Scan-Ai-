import torch
import torch.nn as nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0


def create_model(pretrained=False):
    """EfficientNet-B0 for 1-channel (grayscale) scans and 2 classes: Normal, Tumor.

    pretrained=True starts from ImageNet weights (transfer learning). The first convolution
    expects 3 colour channels, so its weights are summed over RGB into one grayscale channel:
    a gray image then produces the same activations it would as an RGB image with equal channels.
    The API builds the model with pretrained=False and loads the trained weights from disk.
    """
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = efficientnet_b0(weights=weights)

    old = model.features[0][0]
    new = nn.Conv2d(1, old.out_channels, kernel_size=old.kernel_size,
                    stride=old.stride, padding=old.padding, bias=False)
    if pretrained:
        with torch.no_grad():
            new.weight.copy_(old.weight.sum(dim=1, keepdim=True))
    model.features[0][0] = new

    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    return model


def load_model(path, device="cpu"):
    """Build the network and load trained weights, ready for inference."""
    model = create_model(pretrained=False)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.to(device).eval()

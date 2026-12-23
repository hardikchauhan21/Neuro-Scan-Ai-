import os

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

CLASSES = {"normal": 0, "tumor": 1}
ORGANS = ["brain", "breast"]

# Same preprocessing as the API, so training and serving match.
EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),
])

# Light, label-safe augmentation for the training split only.
TRAIN_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.RandomResizedCrop(224, scale=(0.9, 1.0)),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),
])


def list_samples(root):
    """Return a list of (path, label, organ) for every PNG under root/organ/class."""
    samples = []
    for organ in ORGANS:
        for cls, label in CLASSES.items():
            folder = os.path.join(root, organ, cls)
            if not os.path.exists(folder):
                continue
            for img in sorted(os.listdir(folder)):
                if img.lower().endswith(".png"):
                    samples.append((os.path.join(folder, img), label, organ))
    return samples


class TumorDataset(Dataset):
    """Grayscale scans labelled Normal (0) or Tumor (1).

    root     : folder with organ/class subfolders (used when samples is None)
    samples  : optional pre-built list of (path, label, organ), e.g. a train/val split
    augment  : apply TRAIN_TRANSFORM instead of EVAL_TRANSFORM
    """

    def __init__(self, root=None, samples=None, augment=False):
        if samples is None:
            samples = list_samples(root)
        self.samples = samples
        self.transform = TRAIN_TRANSFORM if augment else EVAL_TRANSFORM

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label, _ = self.samples[index]
        image = Image.open(path).convert("L")
        return self.transform(image), label

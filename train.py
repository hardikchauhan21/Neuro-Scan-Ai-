"""Train NeuroScan's EfficientNet-B0 with a proper train / validation / test split.

- 15% of the training images (stratified by organ and class) become a validation set.
- Augmentation is applied to the training split only.
- Starts from ImageNet weights (transfer learning), adapted to grayscale input.
- Class-weighted loss, so the smaller class is not ignored.
- Learning rate is cut when validation F1 stalls; training stops early when it stops improving.
- The checkpoint with the best validation F1 (Tumor class) is saved as models/original_model.pth.
- scripts/train_counterfactual.py then trains best_model.pth, the model that the app serves.
- The test set is touched once, at the end, to report final metrics.
"""
import json
import random

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from metrics import compute_metrics, predict_all
from models.efficientnet import create_model
from src.dataset import TumorDataset, list_samples

SEED = 42
EPOCHS = 20
PATIENCE = 4          # stop if validation F1 has not improved for this many epochs
BATCH_SIZE = 16
LR = 1e-4
VAL_FRAC = 0.15
TRAIN_DIR = "merged_dataset/train"
TEST_DIR = "merged_dataset/test"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def stratified_split(samples, val_frac, seed):
    """Split so every (organ, class) group keeps the same share in train and val."""
    rng = random.Random(seed)
    groups = {}
    for s in samples:
        groups.setdefault((s[2], s[1]), []).append(s)
    train, val = [], []
    for key in sorted(groups):
        items = groups[key][:]
        rng.shuffle(items)
        n_val = max(1, int(round(len(items) * val_frac)))
        val.extend(items[:n_val])
        train.extend(items[n_val:])
    return train, val


def main():
    set_seed(SEED)
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    print("Using device:", device)

    train_samples, val_samples = stratified_split(list_samples(TRAIN_DIR), VAL_FRAC, SEED)
    train_ds = TumorDataset(samples=train_samples, augment=True)
    val_ds = TumorDataset(samples=val_samples, augment=False)
    test_ds = TumorDataset(TEST_DIR, augment=False)
    print(f"Train {len(train_ds)} | Validation {len(val_ds)} | Test {len(test_ds)}")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    model = create_model(pretrained=True).to(device)

    # Class weights = inverse frequency, so errors on the rarer class cost more.
    counts = np.bincount([s[1] for s in train_samples], minlength=2)
    class_weights = torch.tensor(counts.sum() / (2.0 * np.maximum(counts, 1)), dtype=torch.float32)
    print("Train class counts (normal, tumor):", counts.tolist(),
          "| loss weights:", [round(w, 3) for w in class_weights.tolist()])
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
    epochs_without_gain = 0

    history = {"train_loss": [], "train_acc": [], "val_acc": [], "val_f1": []}
    best_f1, best_epoch = -1.0, 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * labels.size(0)
            correct += outputs.argmax(1).eq(labels).sum().item()
            total += labels.size(0)

        y_true, y_pred = predict_all(model, val_loader, device)
        val = compute_metrics(y_true, y_pred)

        history["train_loss"].append(running_loss / total)
        history["train_acc"].append(correct / total)
        history["val_acc"].append(val["accuracy"])
        history["val_f1"].append(val["f1"])

        scheduler.step(val["f1"])
        flag = ""
        if val["f1"] > best_f1:
            best_f1, best_epoch = val["f1"], epoch
            torch.save(model.state_dict(), "models/original_model.pth")
            flag = "  <- best, saved"
            epochs_without_gain = 0
        else:
            epochs_without_gain += 1
        print(
            f"Epoch {epoch}/{EPOCHS} | loss {running_loss / total:.4f} | "
            f"train acc {correct / total:.4f} | val acc {val['accuracy']:.4f} | "
            f"val F1 {val['f1']:.4f}{flag}"
        )
        if epochs_without_gain >= PATIENCE:
            print(f"Early stopping: no validation gain for {PATIENCE} epochs.")
            break

    # Final, one-time evaluation of the best checkpoint on the untouched test set.
    model.load_state_dict(torch.load("models/original_model.pth", map_location=device, weights_only=True))
    y_true, y_pred = predict_all(model, test_loader, device)
    test = compute_metrics(y_true, y_pred)
    test["best_epoch"] = best_epoch
    test["sizes"] = {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)}

    print("\nBest epoch:", best_epoch)
    print(json.dumps(test, indent=2))
    with open("metrics.json", "w") as f:
        json.dump({"test": test, "history": history}, f, indent=2)

    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    left.plot(epochs, history["train_loss"], marker="o")
    left.set(title="Training loss", xlabel="Epoch", ylabel="Loss")
    right.plot(epochs, history["train_acc"], marker="o", label="Train")
    right.plot(epochs, history["val_acc"], marker="s", label="Validation")
    right.axvline(best_epoch, linestyle="--", color="gray", label="Best epoch")
    right.set(title="Train vs validation accuracy", xlabel="Epoch", ylabel="Accuracy")
    right.legend()
    fig.savefig("reports/training.png", dpi=150, bbox_inches="tight")
    print("Saved models/original_model.pth, metrics.json, reports/training.png")


if __name__ == "__main__":
    main()

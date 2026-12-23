"""Metrics for the Tumor class (label 1)."""
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score


@torch.no_grad()
def predict_all(model, loader, device):
    model.eval()
    y_true, y_pred = [], []
    for images, labels in loader:
        outputs = model(images.to(device))
        y_pred.extend(outputs.argmax(1).cpu().tolist())
        y_true.extend(labels.tolist())
    return y_true, y_pred


def wilson_interval(correct, n, z=1.96):
    """95% interval for a proportion. Unlike p +/- 1.96*se, it behaves near 0% and 100%."""
    if n == 0:
        return [0.0, 1.0]
    p = correct / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(float(max(0, centre - half)), 4), round(float(min(1, centre + half)), 4)]


def compute_metrics(y_true, y_pred, tumor_prob=None):
    """Accuracy plus precision / recall / F1 for the Tumor class (label 1).

    specificity       = normal scans correctly called Normal
    balanced_accuracy = mean of recall and specificity, so the larger class cannot hide the smaller
    baseline_accuracy = accuracy of always predicting the most common class
    """
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[1], average=None, zero_division=0
    )
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel())
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    n_pos, n = sum(y_true), len(y_true)
    out = {
        "accuracy": round((tp + tn) / n, 4) if n else 0.0,
        "accuracy_95ci": wilson_interval(tp + tn, n),
        "precision": round(float(precision[0]), 4),
        "recall": round(float(recall[0]), 4),
        "recall_95ci": wilson_interval(tp, tp + fn),
        "f1": round(float(f1[0]), 4),
        "specificity": round(float(specificity), 4),
        "specificity_95ci": wilson_interval(tn, tn + fp),
        "balanced_accuracy": round(float((recall[0] + specificity) / 2), 4),
        "baseline_accuracy": round(float(max(n_pos, n - n_pos) / n), 4) if n else 0.0,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }
    if tumor_prob is not None and 0 < n_pos < n:
        out["roc_auc"] = round(float(roc_auc_score(y_true, tumor_prob)), 4)
    return out

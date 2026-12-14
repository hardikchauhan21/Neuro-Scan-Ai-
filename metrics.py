import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support


@torch.no_grad()
def predict_all(model, loader, device):
    model.eval()
    y_true, y_pred = [], []
    for images, labels in loader:
        outputs = model(images.to(device))
        y_pred.extend(outputs.argmax(1).cpu().tolist())
        y_true.extend(labels.tolist())
    return y_true, y_pred


def compute_metrics(y_true, y_pred):
    """Accuracy plus precision / recall / F1 for the Tumor class (label 1).

    specificity       = normal scans correctly called Normal
    balanced_accuracy = mean of recall and specificity, so the larger class cannot hide the smaller
    baseline_accuracy = accuracy of always predicting the most common class
    """
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[1], average=None, zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    n_pos, n = sum(y_true), len(y_true)
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(float(precision[0]), 4),
        "recall": round(float(recall[0]), 4),
        "f1": round(float(f1[0]), 4),
        "specificity": round(float(specificity), 4),
        "balanced_accuracy": round(float((recall[0] + specificity) / 2), 4),
        "baseline_accuracy": round(max(n_pos, n - n_pos) / n, 4) if n else 0.0,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }

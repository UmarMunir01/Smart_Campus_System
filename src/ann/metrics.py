"""Evaluation metrics implemented in pure standard Python.

Computes accuracy, confusion matrix, per-class precision, recall, and F1-score,
and majority-class zero-rule baseline accuracy without external packages.
"""

from collections import Counter
from typing import Any, Dict, List, Tuple


def compute_accuracy(y_true: List[Any], y_pred: List[Any]) -> float:
    """Calculate simple classification accuracy ratio: correct / total.

    Args:
        y_true: Ground truth target labels.
        y_pred: Predicted labels.

    Returns:
        Accuracy float in range [0.0, 1.0].
    """
    if not y_true or len(y_true) != len(y_pred):
        return 0.0
    correct = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp)
    return correct / len(y_true)


def compute_majority_class_baseline(y_true: List[Any]) -> Tuple[Any, float]:
    """Calculate the majority-class baseline accuracy (Zero-Rule predictor).

    Args:
        y_true: List of ground truth labels.

    Returns:
        Tuple of (majority_class_label, baseline_accuracy_float).
    """
    if not y_true:
        return None, 0.0
    counts = Counter(y_true)
    majority_label, max_count = counts.most_common(1)[0]
    baseline_acc = max_count / len(y_true)
    return majority_label, baseline_acc


def compute_confusion_matrix(
    y_true: List[Any], y_pred: List[Any], labels: List[Any]
) -> Dict[Any, Dict[Any, int]]:
    """Compute confusion matrix as a nested dictionary mapping [actual][predicted] -> count.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        labels: Complete list of expected distinct label classes.

    Returns:
        Nested dictionary: matrix[actual_label][predicted_label] = count.
    """
    matrix: Dict[Any, Dict[Any, int]] = {
        act: {pred: 0 for pred in labels} for act in labels
    }
    for yt, yp in zip(y_true, y_pred):
        if yt in matrix and yp in matrix[yt]:
            matrix[yt][yp] += 1
    return matrix


def compute_precision_recall_f1(
    y_true: List[Any], y_pred: List[Any], labels: List[Any]
) -> Dict[str, Dict[str, float]]:
    """Compute per-class precision, recall, and harmonic F1-score.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        labels: List of distinct class labels.

    Returns:
        Dictionary mapping each class to dict containing precision, recall, f1, and support.
    """
    matrix = compute_confusion_matrix(y_true, y_pred, labels)
    metrics: Dict[str, Dict[str, float]] = {}

    for label in labels:
        tp = matrix[label][label]
        fn = sum(matrix[label][pred] for pred in labels if pred != label)
        fp = sum(matrix[actual][label] for actual in labels if actual != label)
        support = tp + fn

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2 * (precision * recall) / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        metrics[str(label)] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
        }

    return metrics


def format_confusion_matrix_text(
    matrix: Dict[Any, Dict[Any, int]], labels: List[Any]
) -> str:
    """Format confusion matrix dictionary into a clear aligned plain-text table.

    Args:
        matrix: Confusion matrix from compute_confusion_matrix.
        labels: List of class labels in display order.

    Returns:
        Formatted ASCII text table string.
    """
    headers = [str(l) for l in labels]
    col_width = max(max(len(h) for h in headers), 7) + 2

    lines = []
    header_line = f"{'Actual \\ Pred':<15}" + "".join(f"{h:>{col_width}}" for h in headers)
    lines.append(header_line)
    lines.append("-" * len(header_line))

    for actual in labels:
        row = f"{str(actual):<15}"
        for pred in labels:
            count = matrix[actual][pred]
            row += f"{count:>{col_width}}"
        lines.append(row)

    return "\n".join(lines)

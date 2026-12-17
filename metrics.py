"""The same 12 metrics used by v12, including macro one-vs-rest PR-AUC."""

import numpy as np
from sklearn.metrics import (
    accuracy_score, adjusted_mutual_info_score, adjusted_rand_score,
    average_precision_score, completeness_score, f1_score,
    fowlkes_mallows_score, homogeneity_score, matthews_corrcoef,
    normalized_mutual_info_score, precision_score, recall_score,
)

METRIC_NAMES = (
    "ARI", "NMI", "AMI", "FMI", "Completeness", "Homogeneity",
    "Accuracy", "Precision", "Recall", "F1", "MCC", "PR-AUC",
)


def one_hot(labels, classes):
    index = {label: i for i, label in enumerate(classes)}
    result = np.zeros((len(labels), len(classes)), dtype=float)
    for row, label in enumerate(labels):
        if label in index:
            result[row, index[label]] = 1.0
    return result


def macro_pr_auc(y_true, scores, classes):
    scores = np.asarray(scores, dtype=float)
    values = []
    for index, label in enumerate(classes):
        binary = (y_true == label).astype(np.int8)
        if binary.any():
            values.append(average_precision_score(binary, scores[:, index]))
    return float(np.mean(values)) if values else np.nan


def metric_set(y_true, y_pred, scores, classes):
    y_true = np.asarray(y_true, dtype=str)
    y_pred = np.asarray(y_pred, dtype=str)
    if not len(y_true):
        return {name: np.nan for name in METRIC_NAMES}
    return {
        "ARI": float(adjusted_rand_score(y_true, y_pred)),
        "NMI": float(normalized_mutual_info_score(y_true, y_pred)),
        "AMI": float(adjusted_mutual_info_score(y_true, y_pred)),
        "FMI": float(fowlkes_mallows_score(y_true, y_pred)),
        "Completeness": float(completeness_score(y_true, y_pred)),
        "Homogeneity": float(homogeneity_score(y_true, y_pred)),
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "F1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "MCC": float(matthews_corrcoef(y_true, y_pred)),
        "PR-AUC": macro_pr_auc(y_true, scores, classes),
    }

"""Métricas para una clasificación con clases ordenadas."""

import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score


def ordinal_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    distance = np.abs(np.asarray(y_true) - np.asarray(y_pred))
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "quadratic_kappa": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")),
        "mean_class_error": float(distance.mean()),
        "within_one_class": float((distance <= 1).mean()),
    }

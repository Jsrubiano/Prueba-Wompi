import numpy as np
import pytest

from price_range.evaluation import ordinal_metrics


def test_perfect_predictions():
    y = np.array([0, 1, 2, 3, 4])
    metrics = ordinal_metrics(y, y)
    assert metrics["macro_f1"] == metrics["accuracy"] == metrics["within_one_class"] == 1
    assert metrics["mean_class_error"] == 0


def test_macro_f1_weights_all_classes_equally():
    # Clase 0: F1 = 0,8889; clase 1: nunca se predice, F1 = 0.
    metrics = ordinal_metrics(np.array([0] * 8 + [1] * 2), np.zeros(10, dtype=int))
    assert metrics["accuracy"] == pytest.approx(0.8)
    assert metrics["macro_f1"] == pytest.approx(0.4444, abs=1e-4)


def test_order_of_classes_matters():
    y = np.array([0, 0, 4, 4])
    near, far = np.array([1, 0, 4, 4]), np.array([4, 0, 4, 4])
    assert ordinal_metrics(y, near)["mean_class_error"] == 0.25
    assert ordinal_metrics(y, far)["mean_class_error"] == 1.0
    assert ordinal_metrics(y, far)["within_one_class"] == 0.75

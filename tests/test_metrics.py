import numpy as np

from metrics import metric_set, one_hot


def test_perfect_metrics():
    classes = ["a", "b", "c"]
    truth = np.asarray(["a", "b", "c", "a"])
    values = metric_set(truth, truth, one_hot(truth, classes), classes)
    assert all(abs(value - 1.0) < 1e-12 for value in values.values())


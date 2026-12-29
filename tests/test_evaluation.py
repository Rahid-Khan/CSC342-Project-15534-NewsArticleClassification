import numpy as np

from src.evaluator import evaluate_predictions


def test_evaluate_predictions_known_fixture():
    y_true = [0, 1, 2, 3]
    y_prob = np.eye(4)
    result = evaluate_predictions(y_true, y_prob, loss=0.01)
    assert result["accuracy"] == 1.0
    assert result["macro_f1"] == 1.0
    assert np.array(result["confusion_matrix"]).shape == (4, 4)
    assert sum(v["support"] for v in result["per_class"].values()) == 4


def test_evaluate_predictions_all_wrong():
    y_true = [0, 0, 1, 1]
    y_prob = np.array([[0.1, 0.9, 0, 0]] * 2 + [[0.9, 0.1, 0, 0]] * 2)
    result = evaluate_predictions(y_true, y_prob)
    assert result["accuracy"] == 0.0

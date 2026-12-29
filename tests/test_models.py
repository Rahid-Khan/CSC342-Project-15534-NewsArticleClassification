import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import pytest
import tensorflow as tf

from src.architectures import build_model, build_vectorizer
from src.config import MODEL_FILES


@pytest.fixture(scope="module")
def vectorizer():
    texts = ["world leaders meet for summit talks",
             "team wins the football match tonight",
             "stocks rise as company profits grow",
             "new software improves computer speed"] * 4
    return build_vectorizer(texts)


@pytest.mark.parametrize("kind", ["simple_rnn", "lstm"])
def test_architecture_builds_and_outputs_four_probabilities(kind, vectorizer):
    model = build_model(kind, vectorizer)
    probs = model.predict(
        tf.constant([["the team won the match"]]), verbose=0)[0]
    assert probs.shape == (4,)
    assert np.all(probs >= 0) and np.all(probs <= 1)
    assert abs(probs.sum() - 1.0) < 1e-5


@pytest.mark.parametrize("kind", ["simple_rnn", "lstm"])
def test_saved_model_loads_and_predicts(kind):
    if not MODEL_FILES[kind].exists():
        pytest.skip("trained model not present yet")
    from src.inference import predict
    result = predict(kind, "Scientists develop new AI processor",
                     "Researchers unveiled a faster chip for artificial "
                     "intelligence applications.")
    assert result["predicted_class"] in (
        "World", "Sports", "Business", "Science & Technology")
    assert abs(sum(result["class_probabilities"].values()) - 1.0) < 1e-4
    assert result["confidence"] == max(result["class_probabilities"].values())

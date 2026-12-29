"""Real-time inference with the saved Keras models.

No keyword rules and no hardcoded predictions: every probability
comes from running the trained Simple RNN / LSTM network.
"""
import json
import re
import time

import numpy as np

from .config import (CLASS_NAMES, MODEL_FILES, MODELS_DIR, SEQUENCE_LENGTH)
from .preprocessing import clean_text, validate_article

_cache = {}


def load_metadata():
    path = MODELS_DIR / "model_metadata.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def best_model_kind():
    return load_metadata().get("best_model", "lstm")


def load_model(kind):
    if kind not in _cache:
        import tensorflow as tf  # local import: app starts faster
        path = MODEL_FILES[kind]
        if not path.exists():
            raise FileNotFoundError(
                f"Trained model not found: {path.name}. "
                "Run: python -m scripts.train --mode full --model all")
        _cache[kind] = tf.keras.models.load_model(path)
    return _cache[kind]


def predict(kind, headline, article):
    """Classify one article. Returns a structured result dict."""
    text = clean_text(f"{headline or ''} {article or ''}")
    ok, message = validate_article(text)
    if not ok:
        raise ValueError(message)
    model = load_model(kind)
    start = time.perf_counter()
    import tensorflow as tf
    probs = model.predict(tf.constant([[text]]), verbose=0)[0]
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    probs = np.asarray(probs, dtype=float)
    assert probs.shape == (4,) and np.all(np.isfinite(probs))
    idx = int(probs.argmax())
    words = re.findall(r"[A-Za-z0-9']+", text.lower())
    warnings = []
    if float(probs[idx]) < 0.50:
        warnings.append("Low model confidence: the article may be ambiguous "
                        "or outside the four AG News categories.")
    if len(words) > SEQUENCE_LENGTH:
        warnings.append(f"Article truncated to the first {SEQUENCE_LENGTH} tokens "
                        "for classification.")
    return {
        "predicted_class": CLASS_NAMES[idx],
        "class_index": idx,
        "confidence": float(probs[idx]),
        "class_probabilities": {CLASS_NAMES[i]: float(probs[i]) for i in range(4)},
        "selected_model": kind,
        "inference_time_ms": float(elapsed_ms),
        "word_count": len(words),
        "truncated": len(words) > SEQUENCE_LENGTH,
        "warnings": warnings,
        "cleaned_text": text,
    }


def occlusion_explanation(kind, headline, article, top_n=8):
    """Approximate local sensitivity: remove one word at a time (batched)
    and measure the drop in the originally predicted class score.
    This is NOT attention and not proof of model reasoning."""
    base = predict(kind, headline, article)
    text = base["cleaned_text"]
    words = text.split()
    if len(words) > 60:
        words = words[:60]
    model = load_model(kind)
    variants = [" ".join(words[:i] + words[i + 1:]) for i in range(len(words))]
    import tensorflow as tf
    probs = model.predict(tf.data.Dataset.from_tensor_slices(
        [[v] for v in variants]).batch(64), verbose=0)
    target = base["class_index"]
    impacts = []
    seen = set()
    for word, prob in zip(words, probs):
        key = word.lower().strip(".,!?;:'\"()")
        if not key or key in seen:
            continue
        seen.add(key)
        impacts.append({"word": key,
                        "impact": float(base["confidence"] - prob[target])})
    impacts.sort(key=lambda r: r["impact"], reverse=True)
    return {"base": base, "supporting": impacts[:top_n],
            "opposing": [r for r in reversed(impacts) if r["impact"] < 0][:top_n]}

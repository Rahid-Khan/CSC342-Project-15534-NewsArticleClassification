"""Allocated architectures for TXT-02: Simple RNN vs LSTM.

Both configurations share the identical vocabulary, sequence length,
embedding dimension, dense head, dropout, optimizer and training data.
The ONLY difference is the recurrent layer, so the comparison isolates
the effect of LSTM gating versus a plain recurrent hidden state.
"""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from .config import (BATCH_SIZE, DENSE_UNITS, DROPOUT, EMBEDDING_DIM,
                     LEARNING_RATE, MAX_TOKENS, RECURRENT_UNITS,
                     SEQUENCE_LENGTH)


def build_vectorizer(train_texts):
    """Keras TextVectorization adapted ONLY on training text (no leakage)."""
    vectorizer = layers.TextVectorization(
        max_tokens=MAX_TOKENS,
        output_mode="int",
        output_sequence_length=SEQUENCE_LENGTH,
        standardize="lower_and_strip_punctuation",
        split="whitespace",
        name="text_vectorization",
    )
    vectorizer.adapt(tf.data.Dataset.from_tensor_slices(train_texts).batch(1024))
    return vectorizer


def build_model(kind: str, vectorizer) -> keras.Model:
    """kind: 'simple_rnn' or 'lstm'. Input is a raw (cleaned) string."""
    if kind not in ("simple_rnn", "lstm"):
        raise ValueError(f"Unknown model kind: {kind}")
    inputs = keras.Input(shape=(1,), dtype=tf.string, name="article_text")
    x = vectorizer(inputs)
    x = layers.Embedding(
        input_dim=MAX_TOKENS,
        output_dim=EMBEDDING_DIM,
        mask_zero=True,
        name="embedding",
    )(x)
    x = layers.SpatialDropout1D(0.2, name="embedding_dropout")(x)
    if kind == "simple_rnn":
        x = layers.SimpleRNN(RECURRENT_UNITS, name="simple_rnn")(x)
    else:
        x = layers.LSTM(RECURRENT_UNITS, name="lstm")(x)
    x = layers.Dropout(DROPOUT, name="dropout")(x)
    x = layers.Dense(DENSE_UNITS, activation="relu", name="dense_hidden")(x)
    outputs = layers.Dense(4, activation="softmax", name="category_softmax")(x)
    model = keras.Model(inputs, outputs, name=f"newslens_{kind}")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def architecture_summary(model) -> list:
    rows = []
    for layer in model.layers:
        try:
            out_shape = str(layer.output_shape)
        except Exception:
            out_shape = "-"
        rows.append({
            "layer": layer.name,
            "type": layer.__class__.__name__,
            "output_shape": out_shape,
            "parameters": int(layer.count_params()),
        })
    return rows

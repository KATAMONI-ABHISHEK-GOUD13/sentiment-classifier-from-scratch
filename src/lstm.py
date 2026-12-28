"""Model 2 - LSTM (deep learning).

A ``TextVectorization`` layer is baked into the model so the saved artifact
accepts raw strings directly. That keeps inference trivial (no separate
tokenizer file to ship) and guarantees train/serve preprocessing parity.

Architecture: TextVectorization -> Embedding -> Bidirectional LSTM -> Dropout
-> Dense(sigmoid).
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models


def build_lstm(
    train_texts,
    vocab_size: int = 20000,
    sequence_length: int = 250,
    embedding_dim: int = 64,
    lstm_units: int = 64,
    seed: int = 42,
):
    tf.keras.utils.set_random_seed(seed)

    vectorizer = layers.TextVectorization(
        max_tokens=vocab_size,
        output_mode="int",
        output_sequence_length=sequence_length,
    )
    vectorizer.adapt(tf.constant(list(train_texts)))

    model = models.Sequential(
        [
            tf.keras.Input(shape=(1,), dtype=tf.string),
            vectorizer,
            layers.Embedding(vocab_size, embedding_dim, mask_zero=True),
            layers.Bidirectional(layers.LSTM(lstm_units)),
            layers.Dropout(0.5),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        loss="binary_crossentropy",
        optimizer=tf.keras.optimizers.Adam(1e-3),
        metrics=["accuracy"],
    )
    return model


def train_lstm(
    train_texts,
    train_labels,
    val_texts,
    val_labels,
    epochs: int = 5,
    batch_size: int = 64,
    **build_kwargs,
):
    """Return ``(model, history_dict)``."""
    model = build_lstm(train_texts, **build_kwargs)

    x_train = tf.constant([[t] for t in train_texts])
    x_val = tf.constant([[t] for t in val_texts])
    y_train = np.asarray(train_labels, dtype="float32")
    y_val = np.asarray(val_labels, dtype="float32")

    early = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=2, restore_best_weights=True
    )
    hist = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early],
        verbose=2,
    )
    return model, hist.history


def predict_lstm(model, texts):
    """Return ``(labels, positive_probabilities)`` for a list of raw strings."""
    x = tf.constant([[t] for t in texts])
    probs = model.predict(x, verbose=0).reshape(-1)
    return (probs >= 0.5).astype(int), probs

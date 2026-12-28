"""Model 1 - TF-IDF features + Logistic Regression.

Logistic Regression is normally a single convex fit, which would not give us a
"loss curve" to plot. To produce a genuine per-epoch accuracy/loss curve (as the
task asks) we train the *same* logistic-regression objective with
``SGDClassifier(loss="log_loss")`` and call ``partial_fit`` one epoch at a time,
recording train/validation loss and accuracy after each pass over the data.
"""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, log_loss


def train_baseline(
    train_texts,
    train_labels,
    val_texts,
    val_labels,
    epochs: int = 15,
    max_features: int = 40000,
    seed: int = 42,
):
    """Return ``(model, vectorizer, history)``.

    ``history`` mirrors the Keras ``History.history`` dict so the same plotting
    code works for both models: keys ``accuracy``, ``loss``, ``val_accuracy``,
    ``val_loss``.
    """
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2,
    )
    x_train = vectorizer.fit_transform(train_texts)
    x_val = vectorizer.transform(val_texts)
    y_train = np.asarray(train_labels)
    y_val = np.asarray(val_labels)

    model = SGDClassifier(
        loss="log_loss",        # logistic regression objective
        alpha=1e-5,             # L2 regularisation strength
        random_state=seed,
    )

    history = {"accuracy": [], "loss": [], "val_accuracy": [], "val_loss": []}
    classes = np.array([0, 1])

    for _ in range(epochs):
        model.partial_fit(x_train, y_train, classes=classes)

        train_prob = model.predict_proba(x_train)
        val_prob = model.predict_proba(x_val)
        history["loss"].append(log_loss(y_train, train_prob, labels=classes))
        history["val_loss"].append(log_loss(y_val, val_prob, labels=classes))
        history["accuracy"].append(
            accuracy_score(y_train, train_prob.argmax(axis=1))
        )
        history["val_accuracy"].append(
            accuracy_score(y_val, val_prob.argmax(axis=1))
        )

    return model, vectorizer, history


def predict_baseline(model, vectorizer, texts):
    """Return ``(labels, positive_probabilities)`` for a list of raw strings."""
    features = vectorizer.transform(texts)
    probs = model.predict_proba(features)[:, 1]
    return (probs >= 0.5).astype(int), probs

"""Plotting helpers. All figures are written to disk as PNGs."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # headless / no display needed
import matplotlib.pyplot as plt
import numpy as np


def plot_learning_curves(history: dict, title: str, path: str) -> None:
    """Side-by-side accuracy and loss curves (train vs validation)."""
    epochs = range(1, len(history["loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    ax1.plot(epochs, history["accuracy"], "o-", label="train")
    ax1.plot(epochs, history["val_accuracy"], "o-", label="validation")
    ax1.set_title(f"{title} - accuracy")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("accuracy")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(epochs, history["loss"], "o-", label="train")
    ax2.plot(epochs, history["val_loss"], "o-", label="validation")
    ax2.set_title(f"{title} - loss")
    ax2.set_xlabel("epoch")
    ax2.set_ylabel("loss")
    ax2.legend()
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_confusion(cm: np.ndarray, title: str, path: str) -> None:
    labels = ["negative", "positive"]
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    ax.set_title(f"{title} - confusion matrix")
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, f"{cm[i, j]:,}", ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_comparison(metrics: dict, path: str) -> None:
    """Grouped bar chart comparing the two models across metrics."""
    names = list(metrics.keys())
    keys = ["accuracy", "precision", "recall", "f1"]
    x = np.arange(len(keys))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, name in enumerate(names):
        vals = [metrics[name][k] for k in keys]
        bars = ax.bar(x + (i - 0.5) * width, vals, width, label=name)
        ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=8)
    ax.set_xticks(x, keys)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("score (test set)")
    ax.set_title("Model comparison")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)

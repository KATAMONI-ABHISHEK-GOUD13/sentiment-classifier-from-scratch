"""Train, evaluate, and compare both sentiment models.

Usage examples
--------------
# Quick smoke test on the bundled sample data
python train.py --data data/sample_reviews.csv --quick

# Full run on the Kaggle IMDB 50K CSV
python train.py --data "data/IMDB Dataset.csv"

# Sentiment140 (raw Kaggle CSV)
python train.py --data data/sentiment140.csv --dataset sentiment140 --max-samples 100000
"""

from __future__ import annotations

import argparse
import json
import os
import time

import joblib

from src.baseline import predict_baseline, train_baseline
from src.data import load_dataset, split_dataset
from src.evaluate import compute_metrics, confusion
from src.lstm import predict_lstm, train_lstm
from src.plotting import plot_comparison, plot_confusion, plot_learning_curves

MODELS_DIR = "models"
REPORTS_DIR = "reports"


def parse_args():
    p = argparse.ArgumentParser(description="Train & compare sentiment models.")
    p.add_argument("--data", default="data/sample_reviews.csv",
                   help="Path to the dataset CSV.")
    p.add_argument("--dataset", default="imdb", choices=["imdb", "sentiment140"],
                   help="On-disk format of the dataset.")
    p.add_argument("--text-col", default="review")
    p.add_argument("--label-col", default="sentiment")
    p.add_argument("--max-samples", type=int, default=None,
                   help="Cap the dataset size (stratified).")
    p.add_argument("--baseline-epochs", type=int, default=15)
    p.add_argument("--lstm-epochs", type=int, default=5)
    p.add_argument("--quick", action="store_true",
                   help="Tiny/fast config for a smoke test.")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    if args.quick:
        args.max_samples = args.max_samples or 1500
        args.lstm_epochs = min(args.lstm_epochs, 3)

    print(f"Loading {args.data} (format={args.dataset}) ...")
    df = load_dataset(
        args.data, dataset=args.dataset, text_col=args.text_col,
        label_col=args.label_col, max_samples=args.max_samples, seed=args.seed,
    )
    train, val, test = split_dataset(df, seed=args.seed)
    print(f"  train={len(train)}  val={len(val)}  test={len(test)}  "
          f"(total={len(df)})")

    results = {}

    # ---- Model 1: TF-IDF + Logistic Regression ---------------------------
    print("\n[1/2] Training TF-IDF + Logistic Regression ...")
    t0 = time.time()
    model_b, vec_b, hist_b = train_baseline(
        train["text"], train["label"], val["text"], val["label"],
        epochs=args.baseline_epochs, seed=args.seed,
    )
    b_secs = time.time() - t0
    yb_pred, _ = predict_baseline(model_b, vec_b, test["text"])
    results["TF-IDF + LogReg"] = compute_metrics(test["label"], yb_pred)
    results["TF-IDF + LogReg"]["train_seconds"] = round(b_secs, 1)
    plot_learning_curves(hist_b, "TF-IDF + LogReg",
                         f"{REPORTS_DIR}/baseline_curves.png")
    plot_confusion(confusion(test["label"], yb_pred), "TF-IDF + LogReg",
                   f"{REPORTS_DIR}/baseline_confusion.png")
    joblib.dump({"model": model_b, "vectorizer": vec_b},
                f"{MODELS_DIR}/baseline.joblib")
    print(f"  done in {b_secs:.1f}s  acc={results['TF-IDF + LogReg']['accuracy']:.4f}")

    # ---- Model 2: LSTM ---------------------------------------------------
    print("\n[2/2] Training LSTM ...")
    t0 = time.time()
    model_l, hist_l = train_lstm(
        train["text"], train["label"], val["text"], val["label"],
        epochs=args.lstm_epochs, seed=args.seed,
    )
    l_secs = time.time() - t0
    yl_pred, _ = predict_lstm(model_l, test["text"])
    results["LSTM"] = compute_metrics(test["label"], yl_pred)
    results["LSTM"]["train_seconds"] = round(l_secs, 1)
    plot_learning_curves(hist_l, "LSTM", f"{REPORTS_DIR}/lstm_curves.png")
    plot_confusion(confusion(test["label"], yl_pred), "LSTM",
                   f"{REPORTS_DIR}/lstm_confusion.png")
    model_l.save(f"{MODELS_DIR}/lstm.keras")
    print(f"  done in {l_secs:.1f}s  acc={results['LSTM']['accuracy']:.4f}")

    # ---- Compare & select best ------------------------------------------
    plot_comparison(results, f"{REPORTS_DIR}/comparison.png")
    best_name = max(results, key=lambda k: results[k]["f1"])
    best_key = "baseline" if best_name.startswith("TF-IDF") else "lstm"

    with open(f"{MODELS_DIR}/best.json", "w") as f:
        json.dump({"best": best_key, "name": best_name}, f, indent=2)
    with open(f"{REPORTS_DIR}/metrics.json", "w") as f:
        json.dump({"results": results, "best": best_name,
                   "test_size": len(test)}, f, indent=2)

    print("\n" + "=" * 56)
    print(f"{'model':<20}{'acc':>8}{'prec':>8}{'rec':>8}{'f1':>8}")
    print("-" * 56)
    for name, m in results.items():
        print(f"{name:<20}{m['accuracy']:>8.4f}{m['precision']:>8.4f}"
              f"{m['recall']:>8.4f}{m['f1']:>8.4f}")
    print("=" * 56)
    print(f"Best model: {best_name}  (saved pointer -> models/best.json)")
    print(f"Plots & metrics written to {REPORTS_DIR}/")


if __name__ == "__main__":
    main()

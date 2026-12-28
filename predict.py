"""Run sentiment inference on a custom sentence using the best saved model.

Usage
-----
python predict.py --text "This movie was an absolute masterpiece."
python predict.py --text "Worst purchase I have ever made." --model baseline
echo "the plot dragged and the acting was wooden" | python predict.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from src.preprocess import clean_text

MODELS_DIR = "models"


def load_best_choice(override: str | None) -> str:
    if override:
        return override
    path = os.path.join(MODELS_DIR, "best.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)["best"]
    return "baseline"


def classify(text: str, which: str):
    cleaned = clean_text(text)
    if which == "lstm":
        from src.lstm import predict_lstm
        import tensorflow as tf
        model = tf.keras.models.load_model(f"{MODELS_DIR}/lstm.keras")
        labels, probs = predict_lstm(model, [cleaned])
    else:
        import joblib
        from src.baseline import predict_baseline
        bundle = joblib.load(f"{MODELS_DIR}/baseline.joblib")
        labels, probs = predict_baseline(
            bundle["model"], bundle["vectorizer"], [cleaned]
        )
    return int(labels[0]), float(probs[0])


def main():
    p = argparse.ArgumentParser(description="Classify a sentence's sentiment.")
    p.add_argument("--text", help="Sentence to classify. Reads stdin if omitted.")
    p.add_argument("--model", choices=["baseline", "lstm"], default=None,
                   help="Force a model. Defaults to the best one from training.")
    args = p.parse_args()

    text = args.text if args.text is not None else sys.stdin.read().strip()
    if not text:
        p.error("No input text provided (use --text or pipe via stdin).")

    which = load_best_choice(args.model)
    label, prob = classify(text, which)

    sentiment = "POSITIVE" if label == 1 else "NEGATIVE"
    confidence = prob if label == 1 else 1 - prob
    print(f"\nInput     : {text}")
    print(f"Model     : {which}")
    print(f"Sentiment : {sentiment}")
    print(f"Confidence: {confidence:.1%}  (P(positive)={prob:.3f})\n")


if __name__ == "__main__":
    main()

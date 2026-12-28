"""Dataset loading and splitting.

Supports two on-disk layouts out of the box:

* ``imdb``        – a CSV with a text column and a label column whose values are
                    the strings ``positive`` / ``negative`` (the Kaggle "IMDB
                    Dataset of 50K Movie Reviews" and the bundled sample file).
* ``sentiment140`` – the raw Sentiment140 CSV (no header, latin-1 encoded). The
                    polarity is in column 0 (0 = negative, 4 = positive) and the
                    tweet text is in column 5.

Both are normalised to a DataFrame with two columns: ``text`` (str) and
``label`` (int, 0 = negative, 1 = positive).
"""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from .preprocess import clean_text

_POSITIVE_WORDS = {"positive", "pos", "1", "4"}


def _to_label(value) -> int:
    return 1 if str(value).strip().lower() in _POSITIVE_WORDS else 0


def load_dataset(
    path: str,
    dataset: str = "imdb",
    text_col: str = "review",
    label_col: str = "sentiment",
    max_samples: int | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Load a sentiment dataset into a normalised ``text`` / ``label`` frame."""
    if dataset == "sentiment140":
        df = pd.read_csv(
            path,
            encoding="latin-1",
            header=None,
            names=["polarity", "id", "date", "query", "user", "text"],
        )
        df = df.rename(columns={"polarity": "label"})
        df["label"] = df["label"].apply(_to_label)
    else:  # imdb-style csv
        df = pd.read_csv(path)
        df = df.rename(columns={text_col: "text", label_col: "label"})
        df["label"] = df["label"].apply(_to_label)

    df = df[["text", "label"]].dropna()
    df["text"] = df["text"].map(clean_text)
    df = df[df["text"].str.len() > 0]

    if max_samples is not None and len(df) > max_samples:
        # Stratified down-sample so quick runs stay class-balanced.
        per_class = min(max_samples // 2, int(df["label"].value_counts().min()))
        df = (
            df.groupby("label", group_keys=False)
            .sample(n=per_class, random_state=seed)
            .reset_index(drop=True)
        )

    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def split_dataset(df: pd.DataFrame, seed: int = 42):
    """Stratified 70 / 15 / 15 train / validation / test split."""
    train, temp = train_test_split(
        df, test_size=0.30, stratify=df["label"], random_state=seed
    )
    val, test = train_test_split(
        temp, test_size=0.50, stratify=temp["label"], random_state=seed
    )
    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
    )

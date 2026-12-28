# Sentiment Classifier — from scratch

Businesses receive thousands of customer reviews a day and need to automatically
tell whether each one is **positive** or **negative**. This project trains a
sentiment classifier **from scratch** and compares two fundamentally different
approaches on the same data:

1. **TF-IDF + Logistic Regression** — a classical, sparse linear model.
2. **Bidirectional LSTM** — a neural sequence model with learned embeddings.

It plots learning curves and confusion matrices for each, writes a short
analysis of which wins and why, saves the best model, and ships an inference
script that classifies any sentence you give it.

---

## Results at a glance

On the full IMDB 50K dataset (test split, n=7,500):

| Model | Accuracy | Precision | Recall | F1 | Train time |
|-------|:--------:|:---------:|:------:|:--:|:----------:|
| **TF-IDF + Logistic Regression** | **91.1%** | **91.5%** | **90.6%** | **91.1%** | ~13 s |
| Bidirectional LSTM | 88.7% | 90.5% | 86.6% | 88.5% | ~257 s |

The linear baseline wins on both accuracy and speed; the LSTM trails by ~2.5 F1
points despite taking 20× longer to train. Full reasoning is in
**[ANALYSIS.md](ANALYSIS.md)**.

### Model comparison
![Model comparison](reports/comparison.png)

### Learning curves
| TF-IDF + Logistic Regression | LSTM (overfitting) |
|---|---|
| ![baseline curves](reports/baseline_curves.png) | ![lstm curves](reports/lstm_curves.png) |

### Confusion matrices
| TF-IDF + Logistic Regression | LSTM |
|---|---|
| ![baseline cm](reports/baseline_confusion.png) | ![lstm cm](reports/lstm_confusion.png) |

---

## Setup

```bash
# 1. Clone
git clone https://github.com/KATAMONI-ABHISHEK-GOUD13/sentiment-classifier-from-scratch.git
cd sentiment-classifier-from-scratch

# 2. (recommended) virtual environment
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
# CPU-only machines: pip install tensorflow-cpu instead of tensorflow
```

> First run downloads the small NLTK corpus used to build the bundled sample.
> If you hit an NLTK SSL/download error, run:
> `python -c "import nltk; nltk.download('movie_reviews')"`

---

## Usage

The sample data is included, but trained models are not. Run training below before using inference.


### Train & compare both models
```bash
# Quick smoke test on the bundled sample (fast)
python train.py --data data/sample_reviews.csv --quick

# Full run on the Kaggle IMDB 50K CSV (see data/README.md to get it)
python train.py --data "data/IMDB Dataset.csv"

# Sentiment140 tweets
python train.py --data data/sentiment140.csv --dataset sentiment140 --max-samples 100000
```

Training writes:
- `reports/*_curves.png` — accuracy & loss curves per model
- `reports/*_confusion.png` — confusion matrix per model
- `reports/comparison.png` — side-by-side metric comparison
- `reports/metrics.json` — all numbers
- `models/baseline.joblib`, `models/lstm.keras` — saved models
- `models/best.json` — pointer to the better model (by test F1)

### Classify a custom sentence (inference)
```bash
python predict.py --text "This movie was an absolute masterpiece."
python predict.py --text "Worst purchase I have ever made." --model baseline
echo "the plot dragged and the acting was wooden" | python predict.py
```

Example output:
```
Input     : This movie was an absolute masterpiece.
Model     : baseline
Sentiment : POSITIVE
Confidence: 80.3%  (P(positive)=0.803)
```

---

## How it works (approach)

```
raw text ─► clean (src/preprocess.py) ─► load + 70/15/15 split (src/data.py)
                                              │
                      ┌───────────────────────┴───────────────────────┐
                      ▼                                                ▼
         TF-IDF (1–2 grams)                            TextVectorization layer
         + SGD LogReg                                  + Embedding
         (src/baseline.py)                             + BiLSTM + Dense
                                                       (src/lstm.py)
                      └───────────────► evaluate, plot, pick best ◄────┘
                                        (src/evaluate.py, plotting.py)
```

- **Preprocessing** is shared and intentionally light (lowercase, strip HTML &
  punctuation) so both models see the same input.
- **Baseline:** TF-IDF unigram+bigram features into logistic regression. To get a
  real per-epoch **loss curve** from an otherwise single-shot model, it is trained
  with `SGDClassifier(loss="log_loss")` via `partial_fit`, recording train/val
  loss and accuracy each epoch.
- **LSTM:** a `TextVectorization` layer is baked into the saved model, so the
  artifact accepts raw strings directly — no separate tokenizer file to ship, and
  guaranteed train/serve preprocessing parity. `EarlyStopping` restores the best
  epoch.
- **Selection:** the model with the higher test F1 is recorded in
  `models/best.json` and used by `predict.py` by default.

### Project layout
```
azentrix-fullstack-task1/
├── train.py              # train + compare both models, emit plots & metrics
├── predict.py            # inference on a custom sentence
├── src/
│   ├── preprocess.py     # text cleaning
│   ├── data.py           # load IMDB / Sentiment140, normalise, split
│   ├── baseline.py       # TF-IDF + Logistic Regression (+ learning curves)
│   ├── lstm.py           # Keras BiLSTM
│   ├── evaluate.py       # metrics + confusion matrix
│   └── plotting.py       # curve / confusion / comparison plots
├── data/                 # sample_reviews.csv + instructions for full datasets
├── models/               # saved models (generated)
├── reports/              # plots + metrics.json (generated)
├── ANALYSIS.md           # written comparison of the two models
└── requirements.txt
```

---

## Demo video

📹 **Loom walkthrough:** _<paste your Loom link here>_

---

## Datasets

Bundled: 2,000-review balanced sample (NLTK `movie_reviews`). For full-scale
runs (IMDB 50K, Sentiment140) see **[data/README.md](data/README.md)**.

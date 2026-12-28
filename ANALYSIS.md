# Analysis — which model performed better and why

> Numbers below come from the bundled 2,000-review demo set
> (`data/sample_reviews.csv`), a 70/15/15 train/val/test split, test size = 300.
> Regenerate everything with `python train.py --data data/sample_reviews.csv`.

## Results (test set)

| Model | Accuracy | Precision | Recall | F1 | Train time |
|-------|:--------:|:---------:|:------:|:--:|:----------:|
| **TF-IDF + Logistic Regression** | **0.907** | 0.877 | 0.947 | **0.910** | ~3 s |
| LSTM (bidirectional) | 0.593 | 0.559 | 0.887 | 0.686 | ~55 s |

**Winner on this dataset: TF-IDF + Logistic Regression**, by a wide margin and
at a fraction of the training cost.

## Why the linear baseline wins here

Sentiment in reviews is carried largely by the *presence* of strong cue words
("masterpiece", "boring", "waste", "brilliant"). TF-IDF turns each review into a
sparse, high-dimensional bag-of-words/bigrams vector, and logistic regression
just needs to learn one weight per term. That is an easy, convex problem that
generalises well even from ~1,400 training examples, which is exactly why the
baseline lands at ~91% F1 almost instantly.

The LSTM has the opposite profile. It learns its own word embeddings *and*
sequence dynamics from scratch — far more parameters and no built-in prior that
"good" should push the prediction positive. With only ~1,400 examples it does not
have enough signal to learn useful representations, so it **overfits hard**:

- In `reports/lstm_curves.png` the training accuracy climbs to ~97% while
  validation accuracy stalls near 63%.
- Training loss collapses toward 0.1 while validation loss *rises* after epoch 3
  — the classic overfitting divergence. Early stopping restores the best epoch,
  which is why the final test accuracy (~59%) is modest rather than terrible.

The confusion matrices (`reports/*_confusion.png`) tell the same story: the LSTM
leans on the positive class (high recall, low precision — it over-predicts
positive), whereas the linear model is balanced across both classes.

## What changes at full scale

This result is dataset-size-dependent, not a verdict that "LSTMs are worse." On
the full **IMDB 50K** corpus the gap narrows sharply and the LSTM typically
reaches the high-80s, because deep models are data-hungry and only pay off once
there are tens of thousands of examples to learn embeddings from. Even then, a
well-tuned TF-IDF + linear model remains a remarkably strong, cheap baseline on
long-form review text — which is the practical takeaway for the business problem
(classify thousands of reviews/day): **start with the linear model**, and only
reach for a neural model if you have the data volume and latency budget to
justify it.

## How "best" is chosen

`train.py` selects the model with the higher **test F1** and writes a pointer to
`models/best.json`. `predict.py` loads that model by default, so inference always
uses the better performer unless overridden with `--model`.

## Possible next steps

- Run on IMDB 50K / Sentiment140 to get headline numbers at scale.
- Swap the LSTM's scratch embeddings for pretrained GloVe vectors, or fine-tune a
  small transformer (e.g. DistilBERT) as a third approach.
- Add character n-grams to the TF-IDF baseline to catch misspellings in tweets.

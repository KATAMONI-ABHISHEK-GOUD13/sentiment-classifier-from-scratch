# Datasets

This folder ships with **`sample_reviews.csv`** — 2,000 balanced, labelled movie
reviews (1,000 positive / 1,000 negative) from the NLTK `movie_reviews` corpus.
It exists so the project runs out of the box for a quick demo. It is small, so
the LSTM overfits on it (see the analysis); use a full dataset below for the
headline numbers.

## Recommended full datasets

### IMDB 50K Movie Reviews (recommended)
- https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews
- Download `IMDB Dataset.csv` (columns: `review`, `sentiment`) into this folder.
- Run: `python train.py --data "data/IMDB Dataset.csv"`

### Sentiment140 (1.6M tweets)
- https://www.kaggle.com/datasets/kazanova/sentiment140
- Download the CSV into this folder.
- Run: `python train.py --data data/sentiment140.csv --dataset sentiment140 --max-samples 100000`

The loader normalises every source to two columns — `text` and `label`
(0 = negative, 1 = positive) — so the rest of the pipeline is dataset-agnostic.

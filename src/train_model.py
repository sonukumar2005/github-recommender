"""
train_model.py
---------------
Builds the TF-IDF vectorizer over the cleaned repo corpus and saves:
  - model/tfidf_vectorizer.joblib   (the fitted vectorizer)
  - model/tfidf_matrix.joblib       (the document-term matrix, sparse)
  - model/repos.joblib              (the dataframe the matrix rows correspond to)

Run this once after build_dataset.py, and again any time the dataset changes.

Usage:
    python -m src.train_model
"""

import os
import logging
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer

from src.preprocessing import preprocess_data

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "github_projects.csv")
MODEL_DIR = os.path.join(BASE_DIR, "model")


def train():
    df = preprocess_data(DATA_PATH)
    if df is None or df.empty:
        raise RuntimeError(f"No usable data found at {DATA_PATH}. Run build_dataset.py first.")

    logger.info("Training TF-IDF vectorizer on %d repos", len(df))

    # ngram_range=(1,2) lets it match short phrases like "machine learning",
    # not just single words. min_df=1 keeps rare-but-relevant terms since our
    # corpus is small (a few hundred docs).
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        min_df=1,
        max_df=0.9,
    )
    tfidf_matrix = vectorizer.fit_transform(df["clean_corpus"])

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(vectorizer, os.path.join(MODEL_DIR, "tfidf_vectorizer.joblib"))
    joblib.dump(tfidf_matrix, os.path.join(MODEL_DIR, "tfidf_matrix.joblib"))
    df.to_csv(os.path.join(MODEL_DIR, "repos.csv"), index=False)

    logger.info(
        "Saved model artifacts to %s (vocab size: %d)",
        MODEL_DIR,
        len(vectorizer.vocabulary_),
    )


if __name__ == "__main__":
    train()

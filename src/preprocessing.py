"""
preprocessing.py
-----------------
Cleans raw repo data and builds the text "corpus" that the TF-IDF
vectorizer will be trained on.

Why we combine description + topics + language into one string:
TF-IDF just counts weighted word overlap, so the richer the text per
document, the better it can distinguish e.g. "react ui components" from
"react native mobile app".
"""

import re
import pandas as pd


def clean_text(text) -> str:
    """Lowercase, strip punctuation (keep + for things like 'C++'), collapse whitespace."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s+]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def build_corpus_text(row: pd.Series) -> str:
    """Combine the useful text fields of one repo into a single document."""
    description = clean_text(row.get("description", ""))
    topics = clean_text(str(row.get("topics", "")).replace(",", " "))
    language = clean_text(str(row.get("language", "")))
    # repeat language + topics once more so they carry a bit more weight
    # than a single incidental word buried in the description
    return f"{description} {topics} {topics} {language} {language}".strip()


def preprocess_data(filepath: str):
    """Load the raw CSV and attach a clean_corpus column ready for vectorizing."""
    try:
        df = pd.read_csv(filepath)
        df["description"] = df["description"].fillna("")
        df["topics"] = df["topics"].fillna("")
        df["language"] = df["language"].fillna("Unknown")
        df["clean_corpus"] = df.apply(build_corpus_text, axis=1)
        # drop repos that ended up with no usable text at all
        df = df[df["clean_corpus"].str.strip() != ""].reset_index(drop=True)
        return df
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

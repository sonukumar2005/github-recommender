"""
recommender.py
---------------
Core recommendation logic.

Architecture (why it's built this way):
  1. OFFLINE MODEL (always available, instant, free):
     A TF-IDF vectorizer trained on ~300 repo descriptions/topics
     (see train_model.py) ranks repos by cosine similarity to the
     user's query. This is the actual "ML" part and always works,
     even with no internet connection.

  2. ONLINE ENRICHMENT (best-effort, cached, never blocking):
     For the top candidates picked by the model, we try to refresh
     their star/fork/updated_at counts from the live GitHub API so
     numbers don't go stale. If GitHub is down, rate-limited, or the
     token is missing, we silently fall back to the numbers already
     stored in the dataset. The UI never breaks because of this.

This hybrid pattern (offline ranking + online freshness layer with a
cache and fallback) mirrors how production recommenders are usually
built, and is a good story to tell in an interview.
"""

import os
import logging
import pandas as pd
from functools import lru_cache

import joblib
import requests
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity

from src.preprocessing import clean_text
from src import cache_utils

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "model")

DIFFICULTY_ORDER = ["Beginner", "Intermediate", "Advanced"]


def classify_difficulty(stars: int) -> str:
    """Bucket a repo by popularity as a rough proxy for how daunting it'll feel to a newcomer."""
    if stars <= 500:
        return "Beginner"
    elif stars <= 5000:
        return "Intermediate"
    return "Advanced"


@lru_cache(maxsize=1)
def _load_model():
    """Load the trained TF-IDF artifacts once per process."""
    vectorizer_path = os.path.join(MODEL_DIR, "tfidf_vectorizer.joblib")
    matrix_path = os.path.join(MODEL_DIR, "tfidf_matrix.joblib")
    repos_path = os.path.join(MODEL_DIR, "repos.csv")

    if not (os.path.exists(vectorizer_path) and os.path.exists(matrix_path) and os.path.exists(repos_path)):
        raise FileNotFoundError(
            "Model artifacts not found in model/. Run `python -m src.build_dataset` "
            "then `python -m src.train_model` first."
        )

    vectorizer = joblib.load(vectorizer_path)
    tfidf_matrix = joblib.load(matrix_path)
    repos_df = pd.read_csv(repos_path)
    repos_df["description"] = repos_df["description"].fillna("")
    repos_df["topics"] = repos_df["topics"].fillna("")
    return vectorizer, tfidf_matrix, repos_df


def _rank_by_similarity(user_input: str, top_k: int):
    """Core ML step: vectorize the query and rank all repos by cosine similarity."""
    vectorizer, tfidf_matrix, repos_df = _load_model()

    query_clean = clean_text(user_input)
    query_vector = vectorizer.transform([query_clean])
    similarities = cosine_similarity(query_vector, tfidf_matrix).flatten()

    ranked_df = repos_df.copy()
    ranked_df["similarity"] = similarities
    ranked_df = ranked_df.sort_values("similarity", ascending=False)

    # Drop repos with essentially zero relevance to the query
    ranked_df = ranked_df[ranked_df["similarity"] > 0.01]

    return ranked_df.head(top_k).to_dict("records")


def _fetch_live_stats(full_name: str, token: str | None) -> dict | None:
    """Best-effort live lookup of one repo's current stars/forks/updated_at, with caching."""
    cache_key = f"repo_stats_{full_name}"
    cached = cache_utils.get(cache_key)
    if cached is not None:
        return cached

    url = f"https://api.github.com/repos/{full_name}"
    headers = {"Accept": "application/vnd.github.v3+json", "User-Agent": "github-recommender-app"}
    if token:
        headers["Authorization"] = f"token {token}"

    try:
        resp = requests.get(url, headers=headers, timeout=5)
        if resp.status_code != 200:
            logger.info("Live lookup for %s returned %s, using cached dataset value", full_name, resp.status_code)
            return None
        data = resp.json()
        stats = {
            "stars": data.get("stargazers_count"),
            "forks": data.get("forks_count"),
            "updated_at": (data.get("updated_at") or "")[:10],
        }
        cache_utils.set(cache_key, stats)
        return stats
    except requests.RequestException as e:
        logger.info("Live lookup for %s failed (%s), using cached dataset value", full_name, e)
        return None


def recommend_projects(user_input: str, top_n: int = 10, sort_by: str = "Stars", difficulty: str = "All"):
    """
    Return up to top_n recommended repos for user_input, ranked by TF-IDF
    cosine similarity, optionally filtered by difficulty, and re-sorted
    per sort_by. Falls back gracefully if the model or the live API is
    unavailable.
    """
    if not user_input or not user_input.strip():
        return []

    token = os.getenv("GITHUB_TOKEN")

    try:
        # Over-fetch candidates so that after difficulty filtering we still
        # have enough to fill top_n.
        candidates = _rank_by_similarity(user_input, top_k=max(top_n * 4, 20))
    except FileNotFoundError as e:
        logger.error(str(e))
        return []

    results = []
    for repo in candidates:
        live_stats = _fetch_live_stats(repo["name"], token)
        stars = live_stats["stars"] if live_stats else int(repo["stars"])
        forks = live_stats["forks"] if live_stats else int(repo["forks"])
        updated_at = live_stats["updated_at"] if live_stats else repo["updated_at"]

        level = classify_difficulty(stars)
        if difficulty != "All" and level != difficulty:
            continue

        results.append({
            "name": repo["name"],
            "url": repo["url"],
            "description": repo["description"] or "No description provided.",
            "stars": stars,
            "forks": forks,
            "language": repo["language"],
            "updated_at": updated_at,
            "difficulty": level,
            "similarity": round(float(repo["similarity"]), 3),
        })

        if len(results) >= top_n:
            break

    if sort_by == "Stars":
        results.sort(key=lambda r: r["stars"], reverse=True)
    elif sort_by == "Recently Updated":
        results.sort(key=lambda r: r["updated_at"], reverse=True)
    # "Relevance" keeps the similarity-based order already produced above

    return results

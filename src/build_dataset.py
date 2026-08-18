"""
build_dataset.py
-----------------
One-time (or periodically re-run) script that pulls a broad, varied set of
GitHub repositories and saves them to data/github_projects.csv.

This CSV is the "training data" for the TF-IDF recommender in
train_model.py. Re-run this occasionally to keep the dataset fresh.

Usage:
    python -m src.build_dataset
"""

import os
import time
import logging
import requests
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# A spread of topics so the dataset isn't just "popular Python repos".
# Each query pulls up to PER_QUERY repos, sorted by stars.
QUERIES = [
    "machine learning language:python",
    "deep learning language:python",
    "data science language:python",
    "natural language processing",
    "computer vision",
    "web framework language:javascript",
    "react components",
    "vue.js framework",
    "backend api language:python",
    "django project",
    "flask project",
    "fastapi project",
    "android app kotlin",
    "ios app swift",
    "devops tools",
    "docker kubernetes",
    "automation scripts python",
    "game engine",
    "blockchain smart contracts",
    "cybersecurity tools",
    # Beginner-skewed queries: sorting by stars naturally surfaces mega-popular
    # repos, so without this the dataset has almost no "Beginner" bucket
    # (see classify_difficulty). These explicit star-range filters fix that.
    "machine learning stars:100..500",
    "web app stars:100..500",
    "python project stars:50..300",
    "javascript project stars:50..300",
    "beginner project stars:20..200",
]

PER_QUERY = 15
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "github_projects.csv")


def fetch_repos_for_query(query: str, token: str | None) -> list[dict]:
    """Fetch top repos for a single search query. Returns [] on failure."""
    url = "https://api.github.com/search/repositories"
    params = {"q": query, "sort": "stars", "order": "desc", "per_page": PER_QUERY}
    headers = {
        "Accept": "application/vnd.github.v3+json",
        "User-Agent": "github-recommender-app",
    }
    if token:
        headers["Authorization"] = f"token {token}"

    try:
        resp = requests.get(url, params=params, headers=headers, timeout=10)
        if resp.status_code != 200:
            logger.warning("Query '%s' failed: %s %s", query, resp.status_code, resp.text[:200])
            return []
        return resp.json().get("items", [])
    except requests.RequestException as e:
        logger.warning("Query '%s' raised %s", query, e)
        return []


def main():
    token = os.getenv("GITHUB_TOKEN")
    all_repos = {}  # keyed by full_name to dedupe

    for i, query in enumerate(QUERIES):
        logger.info("Fetching (%d/%d): %s", i + 1, len(QUERIES), query)
        items = fetch_repos_for_query(query, token)

        for item in items:
            full_name = item.get("full_name")
            if not full_name or full_name in all_repos:
                continue
            all_repos[full_name] = {
                "name": item.get("full_name", "N/A"),
                "url": item.get("html_url", "#"),
                "description": item.get("description") or "",
                "topics": ",".join(item.get("topics", [])),
                "language": item.get("language") or "Unknown",
                "stars": item.get("stargazers_count", 0),
                "forks": item.get("forks_count", 0),
                "updated_at": (item.get("updated_at") or "")[:10],
            }

        # GitHub search API: unauthenticated = 10 req/min, authenticated = 30 req/min.
        # Sleep to stay comfortably under the limit either way.
        time.sleep(2.5 if token else 6.5)

    df = pd.DataFrame(all_repos.values())
    df = df.drop_duplicates(subset="name").reset_index(drop=True)

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    logger.info("Saved %d repos to %s", len(df), OUTPUT_PATH)


if __name__ == "__main__":
    main()

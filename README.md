# GitHub Project Recommender

A content-based recommender system that suggests GitHub repositories matched
to a user's stated interests (e.g. *"machine learning with Python"*), along
with a difficulty rating and a short learning roadmap — served through a
Streamlit UI.

## How it works (architecture)

```
User query (Streamlit UI)
        │
        ▼
clean_text() ──► TF-IDF vectorizer (trained offline on ~360 repos)
        │
        ▼
cosine similarity against pre-computed TF-IDF matrix  ──►  ranked candidates
        │
        ▼
for top candidates: best-effort live GitHub API lookup
   (cached 30 min; falls back to stored stats on failure/rate-limit)
        │
        ▼
difficulty filter + re-sort (Stars / Recently Updated / Relevance)
        │
        ▼
Streamlit UI renders results + rule-based learning path
```

**Why this design:** a pure "call the GitHub Search API live" approach (the
original version of this project) isn't actually a recommender — it's just
a thin wrapper. This version has a real offline model that does relevance
ranking, plus a thin online layer for freshness that degrades gracefully
when GitHub rate-limits or is unreachable. That mirrors how real-world
recommenders separate "offline model" from "online serving."

## The ML: TF-IDF + cosine similarity

- Each repo's description, topics, and language are combined into one text
  document (`src/preprocessing.py`).
- A `TfidfVectorizer` (unigrams + bigrams, English stopwords removed) is
  fit on all ~360 documents (`src/train_model.py`), producing a sparse
  document-term matrix.
- A user's query is cleaned the same way, vectorized with the *same fitted*
  vectorizer, and compared to every repo via cosine similarity.
- Repos below a small similarity threshold are dropped, so nonsense queries
  correctly return "no results" instead of random repos.

This is intentionally TF-IDF rather than embeddings — it's fast, needs no
GPU/API calls, is easy to explain end-to-end in an interview, and is a
legitimate, standard first choice for small content-based recommenders.
(Swapping in `sentence-transformers` embeddings later is a natural
"next step" to mention if asked.)

## Project structure

```
data/               github_projects.csv (fetched dataset), cache/ (API cache, gitignored)
model/              tfidf_vectorizer.joblib, tfidf_matrix.joblib, repos.joblib
src/
  build_dataset.py  fetches repos from the GitHub Search API into data/github_projects.csv
  preprocessing.py  text cleaning + corpus building
  train_model.py    fits & saves the TF-IDF model
  recommender.py    ranking, live enrichment + fallback, difficulty classification
  learning_path.py  small rule-based learning roadmap generator
  cache_utils.py    TTL file cache for GitHub API responses
app/
  app.py            Streamlit UI
tests/              pytest test suite
```

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # optional: add a GitHub token to raise API rate limits
streamlit run app/app.py
```

The app works with **no token** — it just falls back to unauthenticated
GitHub API calls (lower rate limit) and cached/stored data when that's
exhausted. `data/github_projects.csv` and `model/*.joblib` are committed
to the repo so it runs immediately without any fetch/train step.

### Regenerating the dataset / model

```bash
python -m src.build_dataset   # re-fetch repos from GitHub (takes a few minutes)
python -m src.train_model     # retrain the TF-IDF model on the new data
```

### Running tests

```bash
pytest -v
```

## Known limitations / next steps

- The dataset (~360 repos) is small; a production version would pull
  thousands of repos and refresh on a schedule.
- TF-IDF only matches on word overlap, not semantic meaning — swapping in
  sentence embeddings would catch synonyms (e.g. "computer vision" vs
  "image recognition").
- Difficulty is a simple star-count heuristic; a better signal would blend
  in issue/PR activity, contributor count, and documentation quality.
- The learning path generator is rule-based (keyword matching), not ML —
  it's a small, easily-explainable component, not the core of the project.

import pytest
from src.recommender import classify_difficulty, recommend_projects


# ── classify_difficulty ──────────────────────────────────────────────
@pytest.mark.parametrize("stars,expected", [
    (0, "Beginner"),
    (500, "Beginner"),
    (501, "Intermediate"),
    (5000, "Intermediate"),
    (5001, "Advanced"),
    (200_000, "Advanced"),
])
def test_classify_difficulty(stars, expected):
    assert classify_difficulty(stars) == expected


# ── recommend_projects (integration-style, uses the real trained model) ──
# These require model/*.joblib to exist (run build_dataset.py + train_model.py first).

def test_recommend_projects_returns_results_for_known_topic():
    results = recommend_projects("machine learning python", top_n=5, sort_by="Relevance")
    assert len(results) > 0
    assert len(results) <= 5


def test_recommend_projects_respects_top_n():
    results = recommend_projects("web development", top_n=2, sort_by="Stars")
    assert len(results) <= 2


def test_recommend_projects_empty_query_returns_empty_list():
    assert recommend_projects("", top_n=5) == []
    assert recommend_projects("   ", top_n=5) == []


def test_recommend_projects_nonsense_query_returns_no_results():
    results = recommend_projects("zzxxqqjjnonsenseterm12345", top_n=5)
    assert results == []


def test_recommend_projects_each_result_has_expected_fields():
    results = recommend_projects("data science", top_n=3)
    for r in results:
        for field in ["name", "url", "description", "stars", "forks", "language", "updated_at", "difficulty", "similarity"]:
            assert field in r


def test_recommend_projects_difficulty_filter_is_respected():
    results = recommend_projects("python", top_n=10, difficulty="Beginner")
    for r in results:
        assert r["difficulty"] == "Beginner"


def test_recommend_projects_sort_by_stars_is_descending():
    results = recommend_projects("python", top_n=10, sort_by="Stars")
    stars = [r["stars"] for r in results]
    assert stars == sorted(stars, reverse=True)

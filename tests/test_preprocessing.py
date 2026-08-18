import pandas as pd
from src.preprocessing import clean_text, build_corpus_text


def test_clean_text_lowercases_and_strips_punctuation():
    assert clean_text("Machine Learning, in Python!") == "machine learning in python"


def test_clean_text_keeps_plus_sign():
    assert clean_text("C++ project") == "c++ project"


def test_clean_text_handles_non_string_input():
    assert clean_text(None) == ""
    assert clean_text(123) == ""


def test_clean_text_collapses_whitespace():
    assert clean_text("too    many   spaces") == "too many spaces"


def test_build_corpus_text_combines_fields():
    row = pd.Series({
        "description": "A tool for NLP",
        "topics": "nlp,python",
        "language": "Python",
    })
    corpus = build_corpus_text(row)
    assert "nlp" in corpus
    assert "python" in corpus


def test_build_corpus_text_handles_missing_fields():
    row = pd.Series({"description": "", "topics": "", "language": ""})
    # should not raise, just return an (mostly) empty string
    assert build_corpus_text(row) == ""

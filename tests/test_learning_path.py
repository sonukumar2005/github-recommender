from src.learning_path import generate_learning_path


def test_python_ai_path():
    steps = generate_learning_path("AI with Python")
    assert any("python" in s.lower() for s in steps)
    assert len(steps) == 4


def test_web_path():
    steps = generate_learning_path("web development")
    assert any("html" in s.lower() for s in steps)


def test_default_path_for_unknown_topic():
    steps = generate_learning_path("underwater basket weaving")
    assert len(steps) == 4
    assert "fundamentals" in steps[0].lower()


def test_case_insensitivity():
    assert generate_learning_path("PYTHON AI") == generate_learning_path("python ai")

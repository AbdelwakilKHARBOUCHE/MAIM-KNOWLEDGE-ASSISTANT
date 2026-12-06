
import pytest

from app.retrieval.query_expander import QueryExpander


def test_expand_rejects_empty_question():
    with pytest.raises(ValueError):
        QueryExpander().expand("")


def test_expand_rejects_whitespace():
    with pytest.raises(ValueError):
        QueryExpander().expand("   ")


def test_expand_english_title_question():
    result = QueryExpander().expand(
        "What is the full title of MIT course 18.05?"
    )

    assert "opening title slide" in result
    assert "Welcome to 18.05" in result


def test_expand_french_title_question():
    result = QueryExpander().expand(
        "Quel est le titre complet du cours MIT 18.05 ?"
    )

    assert "diapositive" in result
    assert "Welcome to 18.05" in result


def test_expand_preserves_unrelated_question():
    question = "What is probability?"

    result = QueryExpander().expand(question)

    assert result == question

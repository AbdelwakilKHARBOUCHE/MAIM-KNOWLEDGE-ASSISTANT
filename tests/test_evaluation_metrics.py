
from evaluation.metrics import calculate_ranking_metrics


def test_perfect_ranking():

    results = [
        {"page": 1},
        {"page": 2},
        {"page": 3}
    ]

    metrics = calculate_ranking_metrics(
        results,
        relevant_pages=[1, 2],
        k=3
    )

    assert metrics["precision@3"] == 2 / 3
    assert metrics["recall@3"] == 1.0
    assert metrics["mrr@3"] == 1.0
    assert metrics["ndcg@3"] == 1.0


def test_relevant_page_at_second_position():

    results = [
        {"page": 9},
        {"page": 2},
        {"page": 5}
    ]

    metrics = calculate_ranking_metrics(
        results,
        relevant_pages=[2],
        k=3
    )

    assert metrics["precision@3"] == 1 / 3
    assert metrics["recall@3"] == 1.0
    assert metrics["mrr@3"] == 0.5


def test_duplicate_pages_are_removed():

    results = [
        {"page": 2},
        {"page": 2},
        {"page": 3}
    ]

    metrics = calculate_ranking_metrics(
        results,
        relevant_pages=[2],
        k=3
    )

    assert metrics["precision@3"] == 1 / 3
    assert metrics["recall@3"] == 1.0
    assert metrics["mrr@3"] == 1.0
def test_ndcg_penalizes_missing_relevant_pages():
    results = [
        {"page": 31},
        {"page": 32},
        {"page": 27}
    ]

    metrics = calculate_ranking_metrics(
        results,
        relevant_pages=[29, 31],
        k=3
    )

    assert metrics["recall"] == 0.5
    assert metrics["ndcg"] < 1.0
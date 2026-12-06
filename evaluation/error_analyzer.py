
from typing import Any

from evaluation.metrics import calculate_ranking_metrics


def analyze_question(
    question: str,
    expected_pages: list[int],
    results: list[dict[str, Any]],
    k: int = 3,
) -> dict[str, Any]:

    metrics = calculate_ranking_metrics(
        results=results,
        relevant_pages=expected_pages,
        k=k,
    )

    unique_results = []
    seen_pages = set()

    for result in results:
        page = result["page"]

        if page not in seen_pages:
            unique_results.append(result)
            seen_pages.add(page)

    retrieved_pages = [
        result["page"]
        for result in unique_results[:k]
    ]

    expected = set(expected_pages)
    retrieved = set(retrieved_pages)

    missing_pages = sorted(expected - retrieved)
    irrelevant_pages = [
        page for page in retrieved_pages
        if page not in expected
    ]

    if metrics[f"recall@{k}"] == 0:
        status = "failure"
        diagnosis = "No relevant page retrieved in the top results."

    elif missing_pages:
        status = "partial"
        diagnosis = "Some relevant pages are missing from the top results."

    elif metrics[f"precision@{k}"] < 1:
        status = "success_with_noise"
        diagnosis = "All relevant pages found, but irrelevant pages are also retrieved."

    else:
        status = "success"
        diagnosis = "All retrieved pages are relevant."

    return {
        "question": question,
        "expected_pages": sorted(expected),
        "retrieved_pages": retrieved_pages,
        "missing_pages": missing_pages,
        "irrelevant_pages": irrelevant_pages,
        "status": status,
        "diagnosis": diagnosis,
        "metrics": metrics,
    }

def analyze_pipeline_question(
    question: str,
    expected_pages: list[int],
    candidate_results: list[dict[str, Any]],
    final_results: list[dict[str, Any]],
    k: int = 3,
    reranking_applied: bool = False,
) -> dict[str, Any]:
    """
    Analyze whether relevant pages were lost during candidate
    retrieval or during reranking.
    """

    # Deduplicate pages while preserving their ranking order.
    def get_unique_pages(results):
        unique_pages = []
        seen_pages = set()

        for result in results:
            page = result["page"]

            if page not in seen_pages:
                unique_pages.append(page)
                seen_pages.add(page)

        return unique_pages

    candidate_pages = get_unique_pages(candidate_results)
    final_pages = get_unique_pages(final_results)[:k]

    expected = set(expected_pages)
    candidate_set = set(candidate_pages)
    final_set = set(final_pages)

    missing_from_candidates = sorted(expected - candidate_set)
    missing_from_final = sorted(expected - final_set)

    # Find the first rank of each expected page.
    candidate_ranks = {
        page: candidate_pages.index(page) + 1 if page in candidate_pages else None
        for page in sorted(expected)
    }

    final_ranks = {
        page: final_pages.index(page) + 1 if page in final_pages else None
        for page in sorted(expected)
    }

    if missing_from_candidates:
        error_category = "candidate_retrieval_failure"
        diagnosis = (
            "Some relevant pages were not retrieved in the candidate pool."
        )

    elif missing_from_final and reranking_applied:
        error_category = "reranking_failure"
        diagnosis = (
            "Relevant pages were retrieved but BGE did not "
            "rank them in the final Top-K."
        )

    elif missing_from_final:
        error_category = "initial_ranking_failure"
        diagnosis = (
            "Relevant pages were retrieved but did not reach "
            "the initial ranking Top-K."
        )

    else:
        error_category = "complete"
        diagnosis = "All expected pages are present in the final Top-K."

    metrics = calculate_ranking_metrics(
        results=final_results,
        relevant_pages=expected_pages,
        k=k,
    )

    return {
        "question": question,
        "expected_pages": sorted(expected),
        "candidate_pages": candidate_pages,
        "final_pages": final_pages,
        "candidate_ranks": candidate_ranks,
        "final_ranks": final_ranks,
        "missing_from_candidates": missing_from_candidates,
        "missing_from_final": missing_from_final,
        "error_category": error_category,
        "diagnosis": diagnosis,
        "metrics": metrics,
    }

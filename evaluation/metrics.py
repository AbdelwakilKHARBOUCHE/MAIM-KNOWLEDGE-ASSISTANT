
import math


def calculate_ranking_metrics(results, relevant_pages, k=10):

    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError("k must be a positive integer")

    if not relevant_pages:
        raise ValueError("relevant_pages cannot be empty")

    relevant = set(relevant_pages)

    # Deduplicate pages while preserving ranking order
    unique_results = []
    seen_pages = set()

    for result in results:
        if "page" not in result:
            raise ValueError("Each result must contain a page field")

        page = result["page"]

        if page not in seen_pages:
            unique_results.append(result)
            seen_pages.add(page)

    # Evaluate only the first k unique pages
    ranked_pages = [
        result["page"]
        for result in unique_results[:k]
    ]

    relevance = [
        1 if page in relevant else 0
        for page in ranked_pages
    ]

    hits = sum(relevance)

    # Precision@K
    precision = hits / k

    # Recall@K
    recall = hits / len(relevant)

    # MRR@K
    reciprocal_rank = 0.0

    for rank, is_relevant in enumerate(relevance, start=1):
        if is_relevant:
            reciprocal_rank = 1.0 / rank
            break

    # DCG@K
    dcg = sum(
        rel / math.log2(rank + 1)
        for rank, rel in enumerate(relevance, start=1)
    )

    # Ideal DCG@K
    ideal_relevant_count = min(len(relevant), k)

    idcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_relevant_count + 1)
    )

    # NDCG@K
    ndcg = dcg / idcg if idcg > 0 else 0.0

    return {
        f"precision@{k}": precision,
        f"recall@{k}": recall,
        f"mrr@{k}": reciprocal_rank,
        f"ndcg@{k}": ndcg,

        # Backward compatibility
        "precision": precision,
        "recall": recall,
        "mrr": reciprocal_rank,
        "ndcg": ndcg
    }

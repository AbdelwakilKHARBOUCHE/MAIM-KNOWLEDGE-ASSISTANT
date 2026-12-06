
from sentence_transformers import CrossEncoder


class Reranker:
    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3"
    ):
        self.model = CrossEncoder(model_name)

    def rerank(
        self,
        query: str,
        results: list[dict],
        top_k: int = 3
    ) -> list[dict]:

        if not results:
            return []

        # Prepare query-document pairs
        pairs = [
            [query, result["text"]]
            for result in results
        ]

        # Calculate relevance scores
        scores = self.model.predict(pairs)

        # Attach reranking scores
        reranked_results = []

        for result, score in zip(results, scores):
            reranked_results.append({
                **result,
                "rerank_score": float(score)
            })

        # Sort by relevance score
        reranked_results.sort(
            key=lambda item: item["rerank_score"],
            reverse=True
        )

        return reranked_results[:top_k]

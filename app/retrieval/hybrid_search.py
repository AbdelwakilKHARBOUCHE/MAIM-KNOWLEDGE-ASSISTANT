
import re
from rank_bm25 import BM25Okapi

from app.retrieval.semantic_search import SemanticSearch
from app.embeddings.encoder import MultilingualEncoder


def tokenize(text: str) -> list[str]:
    """Convert text into lowercase tokens."""
    return re.findall(
        r"\w+",
        text.lower(),
        flags=re.UNICODE
    )


class HybridSearch:
    def __init__(self, encoder: MultilingualEncoder):
        self.dense_search = SemanticSearch(encoder)
        self.bm25 = None
        self.documents = []

    def build_index(self, documents: list[dict]):
        """Build both dense and sparse indexes."""

        if not documents:
            raise ValueError("No documents provided")

        self.documents = documents

        # 1. Build Dense index using FAISS
        self.dense_search.build_index(documents)

        # 2. Build Sparse index using BM25
        tokenized_corpus = [
            tokenize(doc["text"])
            for doc in documents
        ]

        self.bm25 = BM25Okapi(tokenized_corpus)

        print(
            f"Hybrid index created with {len(documents)} documents"
        )

    def search(
        self,
        query: str,
        top_k: int = 3,
        candidate_k: int = 10,
        rrf_k: int = 60
    ) -> list[dict]:

        if self.bm25 is None:
            raise RuntimeError("Index has not been built")

        # 1. Dense retrieval
        dense_results = self.dense_search.search(
            query,
            top_k=candidate_k
        )

        # 2. Sparse retrieval
        query_tokens = tokenize(query)

        sparse_scores = self.bm25.get_scores(query_tokens)

        # Keep only documents with positive BM25 scores
        sparse_indices = [
            i
            for i, score in enumerate(sparse_scores)
            if score > 0
        ]

        sparse_indices = sorted(
            sparse_indices,
            key=lambda i: sparse_scores[i],
            reverse=True
        )[:candidate_k]

        # 3. Reciprocal Rank Fusion
        fused_scores = {}

        for rank, result in enumerate(
            dense_results,
            start=1
        ):
            key = (
                result["chunk_index"],
                result["page"],
                result["source"]
            )

            fused_scores[key] = (
                fused_scores.get(key, 0)
                + 1 / (rrf_k + rank)
            )

        for rank, index in enumerate(
            sparse_indices,
            start=1
        ):
            doc = self.documents[index]

            key = (
                doc["chunk_index"],
                doc["page"],
                doc["source"]
            )

            fused_scores[key] = (
                fused_scores.get(key, 0)
                + 1 / (rrf_k + rank)
            )

        # 4. Map fused results back to documents
        document_map = {
            (
                doc["chunk_index"],
                doc["page"],
                doc["source"]
            ): doc
            for doc in self.documents
        }

        ranked_keys = sorted(
            fused_scores,
            key=lambda key: fused_scores[key],
            reverse=True
        )[:top_k]

        # 5. Return final results
        results = []

        for key in ranked_keys:
            results.append({
                **document_map[key],
                "rrf_score": fused_scores[key]
            })

        return results


import numpy as np
import pytest

from app.embeddings.encoder import MultilingualEncoder
from app.retrieval.semantic_search import SemanticSearch
from app.retrieval.hybrid_search import HybridSearch
from app.rag.pipeline import RAGPipeline


class FakeEncoder:
    """Deterministic encoder for unit tests."""

    def encode_passages(self, texts):
        return np.array(
            [[1.0, 0.0, 0.0] for _ in texts],
            dtype=np.float32
        )

    def encode_query(self, query):
        return np.array(
            [[1.0, 0.0, 0.0]],
            dtype=np.float32
        )


@pytest.fixture
def sample_documents():
    return [
        {
            "source": "probability.pdf",
            "page": 1,
            "chunk_index": 0,
            "text": "Introduction to probability"
        },
        {
            "source": "statistics.pdf",
            "page": 5,
            "chunk_index": 0,
            "text": "Statistical distributions"
        },
        {
            "source": "markov.pdf",
            "page": 10,
            "chunk_index": 0,
            "text": "Markov chains and stochastic processes"
        }
    ]


def test_semantic_search_builds_index(sample_documents):

    search = SemanticSearch(FakeEncoder())
    search.build_index(sample_documents)

    assert search.index is not None
    assert search.index.ntotal == 3


def test_semantic_search_returns_metadata(sample_documents):

    search = SemanticSearch(FakeEncoder())
    search.build_index(sample_documents)

    results = search.search("probability", top_k=2)

    assert len(results) == 2

    for result in results:
        assert "source" in result
        assert "page" in result
        assert "text" in result
        assert "score" in result


def test_semantic_search_rejects_uninitialized_index():

    search = SemanticSearch(FakeEncoder())

    with pytest.raises(RuntimeError):
        search.search("probability")


def test_hybrid_search_builds_index(sample_documents):

    search = HybridSearch(FakeEncoder())
    search.build_index(sample_documents)

    assert search.dense_search.index.ntotal == 3
    assert search.bm25 is not None


def test_hybrid_search_returns_fused_results(sample_documents):

    search = HybridSearch(FakeEncoder())
    search.build_index(sample_documents)

    results = search.search(
        "probability",
        top_k=2,
        candidate_k=3
    )

    assert len(results) == 2

    for result in results:
        assert "source" in result
        assert "page" in result
        assert "text" in result
        assert "rrf_score" in result
        assert result["rrf_score"] > 0


def test_hybrid_search_rejects_uninitialized_index():

    search = HybridSearch(FakeEncoder())

    with pytest.raises(RuntimeError):
        search.search("probability")


def test_build_context_maps_sources_to_pages():

    pipeline = RAGPipeline()

    results = [
        {
            "source": "probability.pdf",
            "page": 4,
            "text": "Probability is a mathematical framework."
        },
        {
            "source": "statistics.pdf",
            "page": 8,
            "text": "Statistics studies collected data."
        }
    ]

    context = pipeline.build_context(results)

    assert "[S1]" in context
    assert "[S2]" in context

    assert pipeline.source_map["S1"] == {
        "source": "probability.pdf",
        "page": 4
    }

    assert pipeline.source_map["S2"] == {
        "source": "statistics.pdf",
        "page": 8
    }


def test_valid_citations_are_accepted():

    pipeline = RAGPipeline()

    pipeline.source_map = {
        "S1": {"source": "probability.pdf", "page": 4},
        "S2": {"source": "statistics.pdf", "page": 8}
    }

    valid, invalid = pipeline.validate_citations(
        "Probability is important [S1]. Statistics is useful [S2]."
    )

    assert valid == ["S1", "S2"]
    assert invalid == []


def test_invalid_citations_are_detected():

    pipeline = RAGPipeline()

    pipeline.source_map = {
        "S1": {"source": "probability.pdf", "page": 4}
    }

    valid, invalid = pipeline.validate_citations(
        "The answer is supported by [S1] and [S5]."
    )

    assert valid == ["S1"]
    assert invalid == ["S5"]


def test_citations_are_case_insensitive():

    pipeline = RAGPipeline()

    pipeline.source_map = {
        "S1": {"source": "probability.pdf", "page": 4}
    }

    valid, invalid = pipeline.validate_citations(
        "The answer is supported by [s1]."
    )

    assert valid == ["S1"]
    assert invalid == []

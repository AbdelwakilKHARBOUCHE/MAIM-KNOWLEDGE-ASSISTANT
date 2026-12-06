
from pathlib import Path

from app.ingestion.pdf_loader import load_pdf
from app.ingestion.chunker import chunk_documents
from app.embeddings.encoder import MultilingualEncoder
from app.retrieval.hybrid_search import HybridSearch
from app.retrieval.reranker import Reranker
from app.retrieval.query_expander import QueryExpander


ROOT = Path(__file__).resolve().parent.parent
PDF_PATH = ROOT / "data/documents/mit18_05_s22_lec01.pdf"

QUESTION = "À quoi sert le forum Piazza dans ce cours ?"

CANDIDATE_K = 20
TOP_K = 10
RRF_K = 60


def page_key(result):
    return (
        result["source"],
        result["page"],
        result["chunk_index"],
    )


def reciprocal_rank_fusion(
    hybrid_results,
    bge_results,
    rrf_k=60,
):
    fused_scores = {}
    result_map = {}

    rankings = [hybrid_results, bge_results]

    for ranking in rankings:
        for rank, result in enumerate(ranking, start=1):
            key = page_key(result)

            fused_scores[key] = (
                fused_scores.get(key, 0.0)
                + 1.0 / (rrf_k + rank)
            )

            result_map[key] = result

    fused_results = []

    for key, score in fused_scores.items():
        fused_results.append({
            **result_map[key],
            "rrf_score": score,
        })

    fused_results.sort(
        key=lambda item: item["rrf_score"],
        reverse=True,
    )

    return fused_results


def main():

    print("[1] Loading PDF...")
    pages = load_pdf(str(PDF_PATH))

    print("[2] Creating chunks...")
    chunks = chunk_documents(pages)

    print("[3] Loading encoder...")
    encoder = MultilingualEncoder()

    print("[4] Building Hybrid index...")
    hybrid = HybridSearch(encoder)
    hybrid.build_index(chunks)

    print("[5] Loading BGE...")
    reranker = Reranker()

    expander = QueryExpander()
    expanded_question = expander.expand(QUESTION)

    print("\nQuestion:", QUESTION)
    print("Expanded:", expanded_question)

    print("\n[6] Hybrid retrieval...")
    hybrid_results = hybrid.search(
        expanded_question,
        top_k=CANDIDATE_K,
        candidate_k=CANDIDATE_K,
    )

    print("\n[7] BGE reranking...")
    bge_results = reranker.rerank(
        expanded_question,
        hybrid_results,
        top_k=CANDIDATE_K,
    )

    print("\n[8] Reciprocal Rank Fusion...")
    fused_results = reciprocal_rank_fusion(
        hybrid_results,
        bge_results,
        rrf_k=RRF_K,
    )

    print("\nHYBRID TOP 10")
    for rank, result in enumerate(hybrid_results[:TOP_K], 1):
        print(f"Rank {rank:02} | Page {result['page']}")

    print("\nBGE TOP 10")
    for rank, result in enumerate(bge_results[:TOP_K], 1):
        print(
            f"Rank {rank:02} | "
            f"Page {result['page']} | "
            f"Score {result['rerank_score']:.6f}"
        )

    print("\nFUSION TOP 10")
    for rank, result in enumerate(fused_results[:TOP_K], 1):
        print(
            f"Rank {rank:02} | "
            f"Page {result['page']} | "
            f"RRF {result['rrf_score']:.6f}"
        )


if __name__ == "__main__":
    main()

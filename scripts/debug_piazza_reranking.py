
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

K_VALUES = [10, 20, 30]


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

    print("\nOriginal:", QUESTION)
    print("Expanded:", expanded_question)

    for candidate_k in K_VALUES:
        print(f"\n{'=' * 55}")
        print(f"CANDIDATE K = {candidate_k}")
        print("=" * 55)

        candidates = hybrid.search(
            expanded_question,
            top_k=candidate_k,
            candidate_k=candidate_k,
        )

        reranked = reranker.rerank(
            expanded_question,
            candidates,
            top_k=10,
        )

        print("\nBefore BGE:")
        for rank, result in enumerate(candidates, start=1):
            print(
                f"Rank {rank:02} | "
                f"Page {result['page']} | "
                f"{result['text'][:100]}"
            )

        print("\nAfter BGE:")
        for rank, result in enumerate(reranked, start=1):
            print(
                f"Rank {rank:02} | "
                f"Page {result['page']} | "
                f"Score {result['rerank_score']:.6f}"
            )


if __name__ == "__main__":
    main()

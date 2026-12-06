
from pathlib import Path

from app.ingestion.pdf_loader import load_pdf
from app.ingestion.chunker import chunk_documents
from app.embeddings.encoder import MultilingualEncoder
from app.retrieval.hybrid_search import HybridSearch
from app.retrieval.reranker import Reranker


ROOT = Path(__file__).resolve().parent.parent
PDF_PATH = ROOT / "data/documents/mit18_05_s22_lec01.pdf"

CANDIDATE_K = 20
FINAL_K = 20
DISPLAY_K = 10

FAILURE_QUESTIONS = [
    "What is the full title of MIT course 18.05?",
    "What is the difference between permutations and combinations?",
    "Quel est le titre complet du cours MIT 18.05 ?",
    "Quelle est la différence entre une permutation et une combinaison ?",
]


def main():

    print("[1] Loading PDF...")
    pages = load_pdf(str(PDF_PATH))

    print("[2] Creating chunks...")
    chunks = chunk_documents(pages)
    print(f"Created {len(chunks)} chunks.")

    print("[3] Loading encoder...")
    encoder = MultilingualEncoder()

    print("[4] Building Hybrid index...")
    hybrid = HybridSearch(encoder)
    hybrid.build_index(chunks)

    print("[5] Loading BGE...")
    reranker = Reranker()

    print("\n" + "=" * 70)
    print("BGE DEEP FAILURE ANALYSIS")
    print("=" * 70)

    for question in FAILURE_QUESTIONS:

        print("\n" + "-" * 70)
        print("QUESTION:", question)
        print("-" * 70)

        candidates = hybrid.search(
            question,
            top_k=CANDIDATE_K,
            candidate_k=CANDIDATE_K,
        )

        reranked = reranker.rerank(
            question,
            candidates,
            top_k=FINAL_K,
        )

        candidate_ranks = {
            result["page"]: rank
            for rank, result in enumerate(candidates, start=1)
        }

        for rank, result in enumerate(reranked[:DISPLAY_K], start=1):

            page = result["page"]
            original_rank = candidate_ranks.get(page)

            print(f"\nFinal Rank: {rank}")
            print(f"Page: {page}")
            print(f"Candidate Rank: {original_rank}")
            print(f"Rerank Score: {result['rerank_score']:.6f}")
            print("Text:")
            print(result["text"][:500].replace("\n", " "))
            print("-" * 50)


if __name__ == "__main__":
    main()

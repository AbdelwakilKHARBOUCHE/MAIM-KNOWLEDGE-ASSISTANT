
from app.ingestion.pdf_loader import load_pdfs
from app.ingestion.chunker import chunk_documents
from app.embeddings.encoder import MultilingualEncoder
from app.retrieval.hybrid_search import HybridSearch
from app.retrieval.reranker import Reranker

PDF_PATH = "data/documents/mit18_05_s22_lec01.pdf"

QUERIES = [
    "What is the full title of MIT course 18.05?",
    "Quel est le titre complet du cours MIT 18.05 ?",
    "What is Piazza used for in the course?",
    "À quoi sert le forum Piazza dans ce cours ?",
    "What is written on the first page of the MIT 18.05 lecture slides?"
]

def main():
    print("Loading PDF...")
    documents = load_pdfs([PDF_PATH])
    chunks = chunk_documents(documents)

    print("Loading encoder...")
    encoder = MultilingualEncoder()

    print("Building Hybrid index...")
    hybrid = HybridSearch(encoder)
    hybrid.build_index(chunks)

    print("Loading BGE reranker...")
    reranker = Reranker()

    for query in QUERIES:
        print("\n" + "=" * 75)
        print("QUERY:", query)
        print("=" * 75)

        candidates = hybrid.search(
            query,
            top_k=20,
            candidate_k=20
        )

        print("\nHYBRID CANDIDATES — TOP 10")

        for rank, result in enumerate(candidates[:10], start=1):
            print(
                f"{rank}. Page {result['page']} "
                f"| RRF: {result['rrf_score']:.5f}"
            )
            print(result["text"][:180].replace("\n", " "))
            print("-" * 50)

        reranked = reranker.rerank(
            query,
            candidates,
            top_k=20
        )

        print("\nBGE RERANKED RESULTS — TOP 10")

        for rank, result in enumerate(reranked[:10], start=1):
            print(
                f"{rank}. Page {result['page']} "
                f"| BGE: {result['rerank_score']:.5f}"
            )
            print(result["text"][:180].replace("\n", " "))
            print("-" * 50)

if __name__ == "__main__":
    main()

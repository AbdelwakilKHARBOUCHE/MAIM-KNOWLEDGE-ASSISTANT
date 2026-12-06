from app.ingestion.pdf_loader import load_pdf
from app.ingestion.chunker import chunk_documents
from app.embeddings.encoder import MultilingualEncoder
from app.retrieval.hybrid_search import HybridSearch
from app.retrieval.reranker import Reranker


PDF_PATH = "data/documents/mit18_05_s22_lec01.pdf"

print("[1] Loading PDF...")
documents = load_pdf(PDF_PATH)

print("[2] Creating chunks...")
chunks = chunk_documents(documents)

print("[3] Loading encoder...")
encoder = MultilingualEncoder()

print("[4] Building Hybrid index...")
hybrid = HybridSearch(encoder)
hybrid.build_index(chunks)

print("[5] Loading Reranker...")
reranker = Reranker()

query = "Quels sont les sujets introduits dans le premier cours de probabilités ?"

print("\n[6] Hybrid retrieval...")
candidates = hybrid.search(
    query,
    top_k=10,
    candidate_k=10
)

print(f"Retrieved {len(candidates)} candidates.")

print("\n[7] Reranking...")
final_results = reranker.rerank(
    query,
    candidates,
    top_k=3
)

print("\nFINAL RERANKED RESULTS")

for rank, result in enumerate(final_results, start=1):
    print(f"\nRank {rank}")
    print(f"Source: {result['source']}")
    print(f"Page: {result['page']}")
    print(f"Reranker score: {result['rerank_score']:.4f}")
    print(f"Text: {result['text'][:500]}")
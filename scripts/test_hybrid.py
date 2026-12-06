
from app.ingestion.pdf_loader import load_pdf
from app.ingestion.chunker import chunk_documents
from app.embeddings.encoder import MultilingualEncoder
from app.retrieval.hybrid_search import HybridSearch


def main():
    pdf_path = "data/documents/mit18_05_s22_lec01.pdf"

    print("[1] Loading PDF...")
    pages = load_pdf(pdf_path)

    print("[2] Creating chunks...")
    chunks = chunk_documents(pages)

    print("[3] Loading encoder...")
    encoder = MultilingualEncoder()

    print("[4] Building hybrid index...")
    search_engine = HybridSearch(encoder)
    search_engine.build_index(chunks)

    query = "Quels sont les sujets introduits dans le premier cours de probabilités ?"

    print("\n[5] Hybrid search...")
    results = search_engine.search(query, top_k=3)

    for rank, result in enumerate(results, start=1):
        print("\n" + "=" * 55)
        print("Rank:", rank)
        print("Source:", result["source"])
        print("Page:", result["page"])
        print("RRF score:", round(result["rrf_score"], 5))
        print("Text:", result["text"][:400])


if __name__ == "__main__":
    main()

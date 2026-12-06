
from app.ingestion.pdf_loader import load_pdf
from app.ingestion.chunker import chunk_documents

from app.embeddings.encoder import MultilingualEncoder
from app.retrieval.semantic_search import SemanticSearch


def main():
    pdf_path = "data/documents/mit18_05_s22_lec01.pdf"

    print("\n[1] Loading PDF...")
    pages = load_pdf(pdf_path)

    print("[2] Creating chunks...")
    chunks = chunk_documents(
        pages,
        chunk_size=1000,
        overlap=150
    )

    print(f"Pages: {len(pages)}")
    print(f"Chunks: {len(chunks)}")

    print("\n[3] Loading multilingual model...")
    encoder = MultilingualEncoder()

    print("\n[4] Building FAISS index...")
    search_engine = SemanticSearch(encoder)
    search_engine.build_index(chunks)

    query = "Quels sont les sujets introduits dans le premier cours de probabilités ?"

    print("\n[5] Searching...")
    results = search_engine.search(query, top_k=3)

    print("\nSEMANTIC SEARCH RESULTS")

    for rank, result in enumerate(results, start=1):
        print("\n" + "=" * 60)
        print(f"Rank: {rank}")
        print(f"Source: {result['source']}")
        print(f"Page: {result['page']}")
        print(f"Score: {result['score']:.4f}")
        print(f"Text:\n{result['text'][:500]}")


if __name__ == "__main__":
    main()

from app.retrieval.reranker import Reranker

print("Loading BGE Reranker...")

reranker = Reranker()

print("Model loaded successfully!")

query = "What is probability?"

results = [
    {
        "source": "test.pdf",
        "page": 1,
        "chunk_index": 0,
        "text": "Probability is a mathematical framework for studying uncertainty."
    },
    {
        "source": "test.pdf",
        "page": 2,
        "chunk_index": 1,
        "text": "Python is a programming language used in data science."
    },
    {
        "source": "test.pdf",
        "page": 3,
        "chunk_index": 2,
        "text": "Statistics uses data to understand populations and samples."
    }
]

ranked = reranker.rerank(query, results, top_k=3)

print("\nRERANKING RESULTS")

for i, result in enumerate(ranked, start=1):
    print(f"\nRank {i}")
    print(f"Score: {result['rerank_score']:.4f}")
    print(f"Text: {result['text']}")
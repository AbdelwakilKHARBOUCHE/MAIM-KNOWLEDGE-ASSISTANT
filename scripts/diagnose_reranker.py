
import json
from pathlib import Path

from app.ingestion.pdf_loader import load_pdf
from app.ingestion.chunker import chunk_documents

from app.embeddings.encoder import MultilingualEncoder
from app.retrieval.semantic_search import SemanticSearch
from app.retrieval.hybrid_search import HybridSearch, tokenize
from app.retrieval.reranker import Reranker


ROOT = Path(__file__).resolve().parent.parent

PDF_PATH = ROOT / "data/documents/mit18_05_s22_lec01.pdf"
DATASET_PATH = ROOT / "evaluation/retrieval_dataset.json"

CANDIDATE_K = 20
TOP_K = 10


def print_pages(title, results, expected_pages, score_key=None):
    print(f"\n{title}")

    for rank, result in enumerate(results, start=1):
        page = result["page"]
        score = result.get(score_key) if score_key else None

        marker = " <-- RELEVANT" if page in expected_pages else ""

        if score is not None:
            print(
                f"{rank:02d}. Page {page:<3} "
                f"Score: {score:.6f}{marker}"
            )
        else:
            print(
                f"{rank:02d}. Page {page}{marker}"
            )


def contains_relevant_page(results, expected_pages):
    retrieved_pages = {
        result["page"] for result in results
    }

    return bool(retrieved_pages.intersection(expected_pages))


def main():

    print("[1] Loading evaluation dataset...")

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    if not dataset:
        raise ValueError("Evaluation dataset is empty")

    print(f"Loaded {len(dataset)} questions.")

    print("\n[2] Loading PDF...")

    pages = load_pdf(str(PDF_PATH))

    print(f"Loaded {len(pages)} pages.")

    print("\n[3] Creating chunks...")

    chunks = chunk_documents(pages)

    print(f"Created {len(chunks)} chunks.")

    print("\n[4] Loading encoder...")

    encoder = MultilingualEncoder()

    print("\n[5] Building Dense index...")

    dense = SemanticSearch(encoder)
    dense.build_index(chunks)

    print("\n[6] Building Hybrid index...")

    hybrid = HybridSearch(encoder)
    hybrid.build_index(chunks)

    print("\n[7] Loading BGE Reranker...")

    reranker = Reranker()

    summary = {
        "Dense": 0,
        "BM25": 0,
        "Hybrid": 0,
        "Hybrid + BGE": 0
    }

    for index, item in enumerate(dataset, start=1):

        question = item["question"]
        expected_pages = item["expected_pages"]

        print("\n" + "=" * 70)
        print(f"QUESTION {index}/{len(dataset)}")
        print("=" * 70)

        print("Question:", question)
        print("Expected pages:", expected_pages)

        # 1. Dense retrieval
        dense_results = dense.search(
            question,
            top_k=CANDIDATE_K
        )

        # 2. BM25 retrieval
        sparse_scores = hybrid.bm25.get_scores(
            tokenize(question)
        )

        sparse_indices = sorted(
            range(len(sparse_scores)),
            key=lambda i: sparse_scores[i],
            reverse=True
        )[:CANDIDATE_K]

        bm25_results = []

        for rank, doc_index in enumerate(sparse_indices):
            document = hybrid.documents[doc_index]

            bm25_results.append({
                **document,
                "bm25_score": float(
                    sparse_scores[doc_index]
                )
            })

        # 3. Hybrid RRF
        hybrid_results = hybrid.search(
            question,
            top_k=CANDIDATE_K,
            candidate_k=CANDIDATE_K
        )

        # 4. BGE Reranking
        reranked_results = reranker.rerank(
            question,
            hybrid_results,
            top_k=CANDIDATE_K
        )

        # Print results
        print_pages(
            "DENSE TOP 10",
            dense_results[:TOP_K],
            expected_pages,
            "score"
        )

        print_pages(
            "BM25 TOP 10",
            bm25_results[:TOP_K],
            expected_pages,
            "bm25_score"
        )

        print_pages(
            "HYBRID RRF TOP 10",
            hybrid_results[:TOP_K],
            expected_pages,
            "rrf_score"
        )

        print_pages(
            "HYBRID + BGE TOP 10",
            reranked_results[:TOP_K],
            expected_pages,
            "rerank_score"
        )

        # Diagnosis
        stages = {
            "Dense": dense_results,
            "BM25": bm25_results,
            "Hybrid": hybrid_results,
            "Hybrid + BGE": reranked_results
        }

        print("\nDIAGNOSIS")

        for name, results in stages.items():

            found = contains_relevant_page(
                results,
                expected_pages
            )

            if found:
                summary[name] += 1

            status = "FOUND" if found else "MISSING"

            print(f"{name:<20}: {status}")

    # Final summary
    print("\n" + "=" * 70)
    print("FINAL RETRIEVAL DIAGNOSIS")
    print("=" * 70)

    print(
        f"{'Retriever':<22} "
        f"{'Found':>10} "
        f"{'Total':>10} "
        f"{'Recall':>12}"
    )

    for name, found in summary.items():

        total = len(dataset)
        recall = found / total

        print(
            f"{name:<22} "
            f"{found:>10} "
            f"{total:>10} "
            f"{recall:>11.2%}"
        )


if __name__ == "__main__":
    main()


import json
from pathlib import Path

from app.ingestion.pdf_loader import load_pdf
from app.ingestion.chunker import chunk_documents

from app.embeddings.encoder import MultilingualEncoder

from app.retrieval.semantic_search import SemanticSearch
from app.retrieval.hybrid_search import HybridSearch
from app.retrieval.reranker import Reranker
from app.retrieval.query_expander import QueryExpander

from evaluation.metrics import calculate_ranking_metrics


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

PDF_PATH = ROOT / "data/documents/mit18_05_s22_lec01.pdf"
DATASET_PATH = ROOT / "evaluation/retrieval_dataset.json"

K = 3
CANDIDATE_K = 20
DEBUG_TOP_K = 10


# ============================================================
# DATASET
# ============================================================

def load_dataset():

    if not DATASET_PATH.exists():
        raise FileNotFoundError(DATASET_PATH)

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    if not isinstance(dataset, list) or not dataset:
        raise ValueError("Dataset must be a non-empty list")

    for index, item in enumerate(dataset):

        if not item.get("question"):
            raise ValueError(
                f"Missing question at dataset item {index}"
            )

        if not item.get("expected_pages"):
            raise ValueError(
                f"Missing expected_pages at dataset item {index}"
            )

        if not isinstance(item["expected_pages"], list):
            raise ValueError(
                f"expected_pages must be a list at item {index}"
            )

    return dataset


# ============================================================
# EVALUATION ENGINE
# ============================================================

def evaluate(name, search_function, dataset):

    metric_names = [
        f"precision@{K}",
        f"recall@{K}",
        f"mrr@{K}",
        f"ndcg@{K}"
    ]

    totals = {
        metric: 0.0
        for metric in metric_names
    }

    print("\n" + "=" * 75)
    print(name)
    print("=" * 75)

    for index, item in enumerate(dataset, start=1):

        question = item["question"]
        expected_pages = item["expected_pages"]

        # ----------------------------------------------------
        # RETRIEVAL
        # ----------------------------------------------------

        results = search_function(question)

        # ----------------------------------------------------
        # METRICS
        # ----------------------------------------------------

        metrics = calculate_ranking_metrics(
            results=results,
            relevant_pages=expected_pages,
            k=K
        )

        # Accumulate metrics
        for metric in metric_names:
            totals[metric] += metrics[metric]

        # ----------------------------------------------------
        # RETRIEVED PAGES
        # ----------------------------------------------------

        retrieved_pages = list(
            dict.fromkeys(
                result["page"]
                for result in results
            )
        )[:K]

        # ----------------------------------------------------
        # DISPLAY RESULTS
        # ----------------------------------------------------

        print(
            f"\n[{index}/{len(dataset)}] "
            f"Question: {question}"
        )

        print("Expected pages:", expected_pages)
        print("Retrieved pages:", retrieved_pages)

        print(
            f"P@{K}: {metrics[f'precision@{K}']:.3f} | "
            f"R@{K}: {metrics[f'recall@{K}']:.3f} | "
            f"MRR@{K}: {metrics[f'mrr@{K}']:.3f} | "
            f"NDCG@{K}: {metrics[f'ndcg@{K}']:.3f}"
        )

    # --------------------------------------------------------
    # AVERAGE METRICS
    # --------------------------------------------------------

    count = len(dataset)

    averages = {
        metric: value / count
        for metric, value in totals.items()
    }

    print("\nAVERAGE METRICS")

    for metric, value in averages.items():
        print(f"{metric.upper():<12}: {value:.3f}")

    return averages


# ============================================================
# SEARCH FUNCTIONS
# ============================================================

def create_search_functions(
    dense,
    hybrid,
    reranker,
    query_expander
):

    # --------------------------------------------------------
    # 1. DENSE RETRIEVAL
    # --------------------------------------------------------

    def dense_search(question):

        return dense.search(
            question,
            top_k=CANDIDATE_K
        )

    # --------------------------------------------------------
    # 2. HYBRID RETRIEVAL
    # --------------------------------------------------------

    def hybrid_search(question):

        return hybrid.search(
            question,
            top_k=CANDIDATE_K,
            candidate_k=CANDIDATE_K
        )

    # --------------------------------------------------------
    # 3. HYBRID + BGE
    # --------------------------------------------------------

    def hybrid_reranked_search(question):

        candidates = hybrid.search(
            question,
            top_k=CANDIDATE_K,
            candidate_k=CANDIDATE_K
        )

        return reranker.rerank(
            question,
            candidates,
            top_k=CANDIDATE_K
        )

    # --------------------------------------------------------
    # 4. HYBRID + QUERY EXPANSION
    # --------------------------------------------------------

    def hybrid_expanded_search(question):

        expanded_question = query_expander.expand(question)

        return hybrid.search(
            expanded_question,
            top_k=CANDIDATE_K,
            candidate_k=CANDIDATE_K
        )

    # --------------------------------------------------------
    # 5. HYBRID + QUERY EXPANSION + BGE
    # --------------------------------------------------------

    def hybrid_expanded_reranked_search(question):

        expanded_question = query_expander.expand(question)

        # Step 1: Hybrid retrieval
        candidates = hybrid.search(
            expanded_question,
            top_k=CANDIDATE_K,
            candidate_k=CANDIDATE_K
        )

        # Step 2: BGE reranking
        reranked = reranker.rerank(
            expanded_question,
            candidates,
            top_k=CANDIDATE_K
        )

        # ----------------------------------------------------
        # DEBUG: PIAZZA QUESTIONS
        # ----------------------------------------------------

        if "piazza" in question.lower():

            print("\n========== HYBRID vs BGE ==========")

            print("Original question:", question)
            print("Expanded question:", expanded_question)

            print("\nBefore BGE (Hybrid Retrieval):")

            for rank, result in enumerate(
                candidates[:DEBUG_TOP_K],
                start=1
            ):

                print(
                    f"Rank {rank} | "
                    f"Page: {result['page']} | "
                    f"Score: {result.get('score')}"
                )

            print("\nAfter BGE (Reranking):")

            for rank, result in enumerate(
                reranked[:DEBUG_TOP_K],
                start=1
            ):

                print(
                    f"Rank {rank} | "
                    f"Page: {result['page']} | "
                    f"Rerank score: "
                    f"{result.get('rerank_score')}"
                )

            print("===================================\n")

        return reranked

    # --------------------------------------------------------
    # RETURN CONFIGURATIONS
    # --------------------------------------------------------

    return {
        "Dense": dense_search,

        "Hybrid": hybrid_search,

        "Hybrid + BGE": hybrid_reranked_search,

        "Hybrid + Query Expansion": hybrid_expanded_search,

        "Hybrid + Query Expansion + BGE":
            hybrid_expanded_reranked_search
    }


# ============================================================
# FINAL COMPARISON
# ============================================================

def print_comparison(results):

    print("\n" + "=" * 100)
    print("FINAL COMPARISON")
    print("=" * 100)

    print(
        f"{'Model':<43}"
        f"{'P@3':>10}"
        f"{'R@3':>10}"
        f"{'MRR@3':>10}"
        f"{'NDCG@3':>12}"
    )

    print("-" * 100)

    for name, metrics in results.items():

        print(
            f"{name:<43}"
            f"{metrics['precision@3']:>10.3f}"
            f"{metrics['recall@3']:>10.3f}"
            f"{metrics['mrr@3']:>10.3f}"
            f"{metrics['ndcg@3']:>12.3f}"
        )

    print("=" * 100)


# ============================================================
# MAIN
# ============================================================

def main():

    # --------------------------------------------------------
    # 1. LOAD DATASET
    # --------------------------------------------------------

    print("[1] Loading evaluation dataset...")

    dataset = load_dataset()

    print(f"Loaded {len(dataset)} questions.")

    # --------------------------------------------------------
    # 2. LOAD PDF
    # --------------------------------------------------------

    print("\n[2] Loading PDF...")

    if not PDF_PATH.exists():
        raise FileNotFoundError(PDF_PATH)

    pages = load_pdf(str(PDF_PATH))

    # --------------------------------------------------------
    # 3. CHUNKING
    # --------------------------------------------------------

    print("\n[3] Creating chunks...")

    chunks = chunk_documents(pages)

    if not chunks:
        raise ValueError("No chunks generated.")

    print(f"Created {len(chunks)} chunks.")

    # --------------------------------------------------------
    # 4. LOAD ENCODER
    # --------------------------------------------------------

    print("\n[4] Loading multilingual encoder...")

    encoder = MultilingualEncoder()

    # --------------------------------------------------------
    # 5. BUILD DENSE INDEX
    # --------------------------------------------------------

    print("\n[5] Building Dense index...")

    dense = SemanticSearch(encoder)

    dense.build_index(chunks)

    # --------------------------------------------------------
    # 6. BUILD HYBRID INDEX
    # --------------------------------------------------------

    print("\n[6] Building Hybrid index...")

    hybrid = HybridSearch(encoder)

    hybrid.build_index(chunks)

    # --------------------------------------------------------
    # 7. LOAD BGE RERANKER
    # --------------------------------------------------------

    print("\n[7] Loading BGE Reranker...")

    reranker = Reranker()

    # --------------------------------------------------------
    # 8. INITIALIZE QUERY EXPANDER
    # --------------------------------------------------------

    print("\n[8] Initializing Query Expander...")

    query_expander = QueryExpander()

    print("Query Expander initialized.")

    # --------------------------------------------------------
    # 9. CREATE SEARCH CONFIGURATIONS
    # --------------------------------------------------------

    search_functions = create_search_functions(
        dense=dense,
        hybrid=hybrid,
        reranker=reranker,
        query_expander=query_expander
    )

    # --------------------------------------------------------
    # 10. EVALUATE ALL CONFIGURATIONS
    # --------------------------------------------------------

    evaluation_results = {}

    for name, search_function in search_functions.items():

        evaluation_results[name] = evaluate(
            name=name,
            search_function=search_function,
            dataset=dataset
        )

    # --------------------------------------------------------
    # 11. FINAL COMPARISON
    # --------------------------------------------------------

    print_comparison(evaluation_results)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()

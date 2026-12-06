
import json
from pathlib import Path

from app.ingestion.pdf_loader import load_pdf
from app.ingestion.chunker import chunk_documents

from app.embeddings.encoder import MultilingualEncoder
from app.retrieval.semantic_search import SemanticSearch
from app.retrieval.hybrid_search import HybridSearch
from app.retrieval.reranker import Reranker
from app.retrieval.query_expander import QueryExpander

from evaluation.error_analyzer import analyze_pipeline_question


ROOT = Path(__file__).resolve().parent.parent

PDF_PATH = ROOT / "data/documents/mit18_05_s22_lec01.pdf"
DATASET_PATH = ROOT / "evaluation/retrieval_dataset.json"
REPORT_PATH = ROOT / "evaluation/error_analysis_report.json"

K = 3
CANDIDATE_K = 20

CATEGORIES = [
    "complete",
    "candidate_retrieval_failure",
    "initial_ranking_failure",
    "reranking_failure",
]

CONFIGURATIONS = [
    {
        "name": "Dense",
        "retrieval": "dense",
        "query_expansion": False,
        "reranking": False,
    },
    {
        "name": "Hybrid",
        "retrieval": "hybrid",
        "query_expansion": False,
        "reranking": False,
    },
    {
        "name": "Hybrid + BGE",
        "retrieval": "hybrid",
        "query_expansion": False,
        "reranking": True,
    },
    {
        "name": "Hybrid + Query Expansion",
        "retrieval": "hybrid",
        "query_expansion": True,
        "reranking": False,
    },
    {
        "name": "Hybrid + Query Expansion + BGE",
        "retrieval": "hybrid",
        "query_expansion": True,
        "reranking": True,
    },
]


def load_dataset():
    with DATASET_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def calculate_summary(model_reports):
    total = len(model_reports)

    counts = {
        category: sum(
            report["error_category"] == category
            for report in model_reports
        )
        for category in CATEGORIES
    }

    percentages = {
        category: round(
            (count / total) * 100, 2
        ) if total else 0.0
        for category, count in counts.items()
    }

    return {
        "total_questions": total,
        "counts": counts,
        "percentages": percentages,
    }


def run_configuration(
    config,
    dataset,
    dense,
    hybrid,
    reranker,
    query_expander,
):
    model_name = config["name"]

    print(f"\n{'=' * 60}")
    print(f"PIPELINE ERROR ANALYSIS: {model_name}")
    print("=" * 60)

    model_reports = []

    for index, item in enumerate(dataset, start=1):

        question = item["question"]
        expected_pages = item["expected_pages"]

        # Step 1: Query Expansion
        if config["query_expansion"]:
            retrieval_question = query_expander.expand(question)
        else:
            retrieval_question = question

        # Step 2: Candidate Retrieval
        if config["retrieval"] == "dense":

            candidates = dense.search(
                retrieval_question,
                top_k=CANDIDATE_K,
            )

        else:

            candidates = hybrid.search(
                retrieval_question,
                top_k=CANDIDATE_K,
                candidate_k=CANDIDATE_K,
            )

        # Step 3: Optional BGE Reranking
        if config["reranking"]:

            final_results = reranker.rerank(
                retrieval_question,
                candidates,
                top_k=CANDIDATE_K,
            )

        else:
            final_results = candidates

        # Step 4: Error Analysis
        report = analyze_pipeline_question(
            question=question,
            expected_pages=expected_pages,
            candidate_results=candidates,
            final_results=final_results,
            k=K,
            reranking_applied=config["reranking"],
        )

        # Additional experiment metadata
        report["retrieval_question"] = retrieval_question
        report["query_expansion_applied"] = config["query_expansion"]
        report["reranking_applied"] = config["reranking"]

        model_reports.append(report)

        # Display only failed questions
        if report["error_category"] != "complete":

            print(
                f"\n[{index}/{len(dataset)}] "
                f"[{report['error_category'].upper()}] "
                f"{question}"
            )

            print("Expected:", report["expected_pages"])
            print("Candidate pages:", report["candidate_pages"])
            print("Final Top-K:", report["final_pages"])
            print("Candidate ranks:", report["candidate_ranks"])
            print("Final ranks:", report["final_ranks"])
            print("Missing from candidates:", report["missing_from_candidates"])
            print("Missing from final:", report["missing_from_final"])
            print("Diagnosis:", report["diagnosis"])

            if config["query_expansion"]:
                print("Expanded question:", retrieval_question)

    # Step 5: Summary
    summary = calculate_summary(model_reports)

    print("\nSUMMARY")
    print("Total questions:", summary["total_questions"])

    for category in CATEGORIES:
        count = summary["counts"][category]
        percentage = summary["percentages"][category]

        print(
            f"{category:<32}: "
            f"{count:>2} ({percentage:>5.2f}%)"
        )

    return {
        "summary": summary,
        "questions": model_reports,
    }


def print_final_comparison(all_reports):

    print("\n" + "=" * 105)
    print("FINAL ERROR ANALYSIS COMPARISON")
    print("=" * 105)

    header = (
        f"{'Configuration':<40}"
        f"{'Complete':>12}"
        f"{'Candidate':>13}"
        f"{'Initial':>12}"
        f"{'Reranking':>13}"
    )

    print(header)
    print("-" * 105)

    for model_name, data in all_reports.items():

        counts = data["summary"]["counts"]

        print(
            f"{model_name:<40}"
            f"{counts['complete']:>12}"
            f"{counts['candidate_retrieval_failure']:>13}"
            f"{counts['initial_ranking_failure']:>12}"
            f"{counts['reranking_failure']:>13}"
        )

    print("=" * 105)


def main():

    print("[1] Loading dataset...")
    dataset = load_dataset()
    print(f"Loaded {len(dataset)} questions.")

    print("\n[2] Loading PDF...")
    pages = load_pdf(str(PDF_PATH))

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

    print("\n[7] Loading BGE...")
    reranker = Reranker()

    print("\n[8] Initializing Query Expander...")
    query_expander = QueryExpander()

    all_reports = {}

    for config in CONFIGURATIONS:

        result = run_configuration(
            config=config,
            dataset=dataset,
            dense=dense,
            hybrid=hybrid,
            reranker=reranker,
            query_expander=query_expander,
        )

        all_reports[config["name"]] = result

    # Final comparison
    print_final_comparison(all_reports)

    # Save JSON report
    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with REPORT_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            all_reports,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\n" + "=" * 60)
    print("PIPELINE ERROR ANALYSIS COMPLETED")
    print(f"Report saved to: {REPORT_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()

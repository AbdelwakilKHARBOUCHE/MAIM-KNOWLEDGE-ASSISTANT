
import re

from app.ingestion.pdf_loader import load_pdf
from app.ingestion.chunker import chunk_documents
from app.embeddings.encoder import MultilingualEncoder
from app.retrieval.hybrid_search import HybridSearch
from app.retrieval.reranker import Reranker
from app.generation.answer_generator import AnswerGenerator


PDF_PATH = "data/documents/mit18_05_s22_lec01.pdf"


def build_context(results: list[dict]):
    """
    Build context with reliable source identifiers.
    Each source ID is linked to its real PDF and page.
    """

    context_parts = []
    source_map = {}

    for index, result in enumerate(results, start=1):
        source_id = f"S{index}"

        source_map[source_id] = {
            "source": result["source"],
            "page": result["page"]
        }

        context_parts.append(
            f"[{source_id}]\n"
            f"{result['text']}"
        )

    context = "\n\n".join(context_parts)

    return context, source_map




def validate_citations(answer: str, source_map: dict):
    """
    Extract and validate source IDs from different
    LLM citation formats.
    """

    pattern = r"\[(?:Source\s*:?\s*)?(S\d+)\b"

    cited_ids = re.findall(
        pattern,
        answer,
        flags=re.IGNORECASE
    )

    valid_ids = []
    invalid_ids = []

    for source_id in cited_ids:
        source_id = source_id.upper()

        if source_id in source_map:
            if source_id not in valid_ids:
                valid_ids.append(source_id)
        else:
            if source_id not in invalid_ids:
                invalid_ids.append(source_id)

    return valid_ids, invalid_ids



def format_sources(valid_ids: list[str], source_map: dict):
    """
    Convert valid source IDs into real document citations.
    """

    formatted_sources = []

    for source_id in valid_ids:
        source = source_map[source_id]

        formatted_sources.append(
            f"[{source_id}] "
            f"{source['source']} — Page {source['page']}"
        )

    return formatted_sources


def main():

    print("[1] Loading PDF...")
    documents = load_pdf(PDF_PATH)

    print("[2] Creating chunks...")
    chunks = chunk_documents(documents)

    print("[3] Loading embedding model...")
    encoder = MultilingualEncoder()

    print("[4] Building Hybrid index...")
    hybrid = HybridSearch(encoder)
    hybrid.build_index(chunks)

    print("[5] Loading BGE Reranker...")
    reranker = Reranker()

    question = (
        "Quels sont les sujets introduits "
        "dans le premier cours de probabilités ?"
    )

    print("[6] Retrieving candidates...")

    candidates = hybrid.search(
        question,
        top_k=10,
        candidate_k=10
    )

    print(f"Retrieved {len(candidates)} candidates.")

    print("[7] Reranking...")

    results = reranker.rerank(
        question,
        candidates,
        top_k=3
    )

    print("[8] Building context with source IDs...")

    context, source_map = build_context(results)

    print("\nAVAILABLE SOURCES:")

    for source_id, source in source_map.items():
        print(
            f"[{source_id}] "
            f"{source['source']} | Page {source['page']}"
        )

    print("\n[9] Generating answer with APInex...")

    generator = AnswerGenerator()

    answer = generator.generate(
        question=question,
        context=context,
        language="French"
    )

    print("\n" + "=" * 60)
    print("MAIM KNOWLEDGE ASSISTANT")
    print("=" * 60)

    print("\nQUESTION:\n")
    print(question)

    print("\nANSWER:\n")
    print(answer)

    print("\n[10] Validating citations...")

    valid_ids, invalid_ids = validate_citations(
        answer,
        source_map
    )

    print("\nCITATION VALIDATION:")

    if valid_ids:
        print("Valid citations:")

        for citation in format_sources(valid_ids, source_map):
            print(f"- {citation}")
    else:
        print("No valid source citation detected.")

    if invalid_ids:
        print("\nWARNING: Invalid source IDs detected:")

        for source_id in invalid_ids:
            print(f"- [{source_id}]")

    print("\n" + "=" * 60)
    print("RETRIEVED PASSAGES")
    print("=" * 60)

    for result in results:
        print(
            f"\nSource: {result['source']}"
            f"\nPage: {result['page']}"
            f"\nReranker score: "
            f"{result['rerank_score']:.4f}"
            f"\nText: {result['text'][:300]}"
        )


if __name__ == "__main__":
    main()

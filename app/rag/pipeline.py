
import re
from pathlib import Path
from app.ingestion.pdf_loader import load_pdfs
from app.ingestion.chunker import chunk_documents
from app.embeddings.encoder import MultilingualEncoder
from app.retrieval.hybrid_search import HybridSearch
from app.retrieval.reranker import Reranker
from app.generation.answer_generator import AnswerGenerator


class RAGPipeline:

    def __init__(
        self,
        pdf_path: str | None = None,
        documents_dir: str = "data/documents"
    ):
        self.pdf_path = pdf_path
        self.documents_dir = Path(documents_dir)

        self.encoder = None
        self.hybrid = None
        self.reranker = None
        self.generator = None

        self.source_map = {}

        self.initialized = False
        self.document_count = 0
        self.chunk_count = 0

    def get_pdf_paths(self):
        self.documents_dir.mkdir(parents=True, exist_ok=True)

        pdf_paths = sorted(
            self.documents_dir.glob("*.pdf")
        )

        if not pdf_paths and self.pdf_path:
            fallback = Path(self.pdf_path)

            if fallback.exists():
                pdf_paths = [fallback]

        return pdf_paths

    def initialize(self):
        print("Initializing MAIM Knowledge Assistant...")

        self.encoder = MultilingualEncoder()
        self.reranker = Reranker()
        self.generator = AnswerGenerator()

        self.rebuild_index()

        print("RAG Pipeline initialized successfully!")

    def rebuild_index(self):
        pdf_paths = self.get_pdf_paths()

        if not pdf_paths:
            raise FileNotFoundError(
                "No PDF documents found."
            )

        print(
            f"Loading {len(pdf_paths)} PDF document(s)..."
        )

        documents = load_pdfs(
            [str(path) for path in pdf_paths]
        )

        chunks = chunk_documents(documents)

        if not chunks:
            raise ValueError(
                "No extractable text found in PDF documents."
            )

        if self.encoder is None:
            self.encoder = MultilingualEncoder()

        if self.hybrid is None:
            self.hybrid = HybridSearch(self.encoder)

        self.hybrid.build_index(chunks)

        self.document_count = len(pdf_paths)
        self.chunk_count = len(chunks)
        self.initialized = True
        self.source_map = {}

        print(
            f"Indexed {self.document_count} documents "
            f"and {self.chunk_count} chunks."
        )

        return {
            "documents": self.document_count,
            "chunks": self.chunk_count
        }

    @staticmethod
    def build_context_with_sources(results):
        """Build context and source metadata local to one request."""
        context_parts = []
        source_map = {}

        for index, result in enumerate(results, start=1):
            source_id = f"S{index}"

            source_map[source_id] = {
                "source": result["source"],
                "page": result["page"]
            }

            context_parts.append(
                f"[{source_id}]\n{result['text']}"
            )

        return "\n\n".join(context_parts), source_map

    def build_context(self, results):
        """Backward-compatible wrapper returning only the context string."""
        context, source_map = self.build_context_with_sources(results)
        self.source_map = source_map
        return context

    def validate_citations(
        self,
        answer: str,
        source_map: dict | None = None
    ):
        """Validate citations against request-local or legacy source metadata."""
        if source_map is None:
            source_map = self.source_map

        pattern = r"\[(S\d+)\]"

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


    def ask(
        self,
        question: str,
        language: str = "auto"
    ):

        if not self.initialized:
            raise RuntimeError("Pipeline is not initialized")

        if not question or not question.strip():
            raise ValueError("Question cannot be empty")

        question = question.strip()

        # 1. Hybrid Retrieval
        candidates = self.hybrid.search(
            question,
            top_k=10,
            candidate_k=10
        )

        # 2. Cross-Encoder Reranking
        results = self.reranker.rerank(
            question,
            candidates,
            top_k=3
        )

        # 3. Build request-local context and source metadata.
        # Concurrent requests do not share this source map.
        context, source_map = self.build_context_with_sources(results)

        # 4. Generate Answer
        answer = self.generator.generate(
            question=question,
            context=context,
            language=language
        )

        # 5. Validate Source IDs
        valid_ids, invalid_ids = self.validate_citations(answer, source_map)

        # 6. Build trusted source metadata
        sources = [
            {
                "id": source_id,
                "source": source_map[source_id]["source"],
                "page": source_map[source_id]["page"]
            }
            for source_id in valid_ids
        ]

        # 7. Return result
        return {
            "question": question,
            "answer": answer,
            "sources": sources,
            "citation_validation": {
                "valid": (
                    len(valid_ids) > 0
                    and len(invalid_ids) == 0
                ),
                "valid_ids": valid_ids,
                "invalid_ids": invalid_ids
            }
        }


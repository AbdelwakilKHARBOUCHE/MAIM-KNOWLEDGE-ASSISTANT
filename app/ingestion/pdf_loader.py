
from pathlib import Path
import pymupdf


def load_pdfs(pdf_paths: list[str]) -> list[dict]:
    """
    Extract text from multiple PDF files.

    Each extracted page preserves:
    - source filename
    - page number
    - extracted text
    """

    if not pdf_paths:
        raise ValueError("No PDF files provided")

    documents = []

    for pdf_path in pdf_paths:

        path = Path(pdf_path)

        if not path.exists():
            raise FileNotFoundError(
                f"PDF not found: {path}"
            )

        if not path.is_file():
            raise ValueError(
                f"Not a file: {path}"
            )

        if path.suffix.lower() != ".pdf":
            raise ValueError(
                f"Unsupported file format: {path.name}"
            )

        try:
            with pymupdf.open(path) as pdf:

                for page_number, page in enumerate(
                    pdf,
                    start=1
                ):
                    text = page.get_text("text").strip()

                    if not text:
                        continue

                    documents.append({
                        "source": path.name,
                        "page": page_number,
                        "text": text
                    })

        except Exception as error:
            raise ValueError(
                f"Could not read PDF {path.name}: {error}"
            ) from error

    return documents


def load_pdf(pdf_path: str) -> list[dict]:
    """
    Backward-compatible single PDF loader.
    """

    return load_pdfs([pdf_path])

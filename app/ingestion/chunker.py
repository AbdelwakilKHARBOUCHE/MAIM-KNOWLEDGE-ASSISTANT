
def chunk_documents(
    documents: list[dict],
    chunk_size: int = 1000,
    overlap: int = 150
) -> list[dict]:
    """
    Split extracted PDF pages into overlapping text chunks.
    Each chunk preserves its source and page number.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between 0 and chunk_size")

    chunks = []

    for document in documents:
        text = document["text"].strip()

        if not text:
            continue

        start = 0
        chunk_index = 0

        while start < len(text):
            end = min(start + chunk_size, len(text))

            # Prefer ending at a word boundary.
            if end < len(text):
                boundary = text.rfind(" ", start, end)

                if boundary > start:
                    end = boundary

            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append({
                    "source": document["source"],
                    "page": document["page"],
                    "chunk_index": chunk_index,
                    "text": chunk_text
                })

                chunk_index += 1

            if end >= len(text):
                break

            start = end - overlap

    return chunks

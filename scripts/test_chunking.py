from app.ingestion.chunker import chunk_documents


def test_long_document():
    long_text = ("Probability and statistics are important. " * 100)

    document = [{
        "source": "test.pdf",
        "page": 1,
        "text": long_text
    }]

    chunks = chunk_documents(
        document,
        chunk_size=1000,
        overlap=150
    )

    print("Original characters:", len(long_text))
    print("Generated chunks:", len(chunks))

    for chunk in chunks:
        print(
            f"Chunk {chunk['chunk_index']} | "
            f"Page {chunk['page']} | "
            f"Characters: {len(chunk['text'])}"
        )

    assert len(chunks) > 1
    assert all(len(chunk["text"]) <= 1000 for chunk in chunks)
    assert all(chunk["source"] == "test.pdf" for chunk in chunks)

    print("\nLONG DOCUMENT TEST PASSED")


if __name__ == "__main__":
    test_long_document()
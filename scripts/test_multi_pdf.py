
from app.ingestion.pdf_loader import load_pdf, load_pdfs


PDF_PATH = "data/documents/mit18_05_s22_lec01.pdf"


def main():

    print("[1] Testing single PDF...")
    single_documents = load_pdf(PDF_PATH)

    print(f"Extracted pages: {len(single_documents)}")

    print("\n[2] Testing multiple PDF loader...")

    multiple_documents = load_pdfs([
        PDF_PATH,
        PDF_PATH
    ])

    print(
        f"Total extracted pages: "
        f"{len(multiple_documents)}"
    )

    print("\n[3] Checking metadata...")

    for document in multiple_documents[:3]:
        assert "source" in document
        assert "page" in document
        assert "text" in document

        print(
            f"Source: {document['source']} | "
            f"Page: {document['page']}"
        )

    assert len(multiple_documents) == (
        2 * len(single_documents)
    )

    print("\nMULTI-PDF LOADER TEST PASSED!")


if __name__ == "__main__":
    main()


from app.ingestion.pdf_loader import load_pdf


def main():
    pdf_path = "data/documents/mit18_05_s22_lec01.pdf"

    documents = load_pdf(pdf_path)

    print(f"Extracted pages: {len(documents)}")

    for document in documents[:3]:
        print("\n" + "=" * 50)
        print(f"Source: {document['source']}")
        print(f"Page: {document['page']}")
        print(document["text"][:500])


if __name__ == "__main__":
    main()

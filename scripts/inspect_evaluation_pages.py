
from pathlib import Path
import pymupdf

PDF_PATH = Path("data/documents/mit18_05_s22_lec01.pdf")
OUTPUT_PATH = Path("evaluation/page_inventory.txt")


def main():
    if not PDF_PATH.exists():
        raise FileNotFoundError(f"PDF not found: {PDF_PATH}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with pymupdf.open(PDF_PATH) as pdf:
        total_pages = len(pdf)

        with OUTPUT_PATH.open("w", encoding="utf-8") as output:
            for page_number, page in enumerate(pdf, start=1):
                text = page.get_text("text").strip()

                output.write(f"\n{'=' * 70}\n")
                output.write(f"PAGE {page_number}\n")
                output.write(f"{'=' * 70}\n")
                output.write(text if text else "[NO TEXT FOUND]")
                output.write("\n")

    print(f"Page inventory created: {OUTPUT_PATH}")
    print(f"Total pages: {total_pages}")

if __name__ == "__main__":
    main()


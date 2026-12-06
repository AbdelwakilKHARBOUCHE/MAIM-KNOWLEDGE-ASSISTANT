import json
from pathlib import Path

DATASET_PATH = Path("evaluation/retrieval_dataset.json")

TARGET_QUESTIONS = [
    "What is the full title of MIT course 18.05?",
    "Quel est le titre complet du cours MIT 18.05 ?",
    "What is the difference between permutations and combinations?",
    "Quelle est la différence entre une permutation et une combinaison ?",
]


def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    print("=" * 70)
    print("GROUND TRUTH INSPECTION")
    print("=" * 70)

    found = 0

    for target in TARGET_QUESTIONS:
        match = next(
            (
                item for item in dataset
                if item.get("question", "").strip().lower()
                == target.strip().lower()
            ),
            None
        )

        print(f"\nQUESTION: {target}")

        if match:
            print(json.dumps(
                match,
                indent=4,
                ensure_ascii=False
            ))
            found += 1
        else:
            print("NOT FOUND")

    print("\n" + "=" * 70)
    print(f"Found: {found}/4 questions")
    print("=" * 70)


if __name__ == "__main__":
    main()
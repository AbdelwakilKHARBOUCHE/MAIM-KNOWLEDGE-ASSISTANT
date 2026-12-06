
from evaluation.error_analyzer import analyze_question

results = [
    {"page": 34, "text": "MIT course title"},
    {"page": 7, "text": "Piazza"},
    {"page": 3, "text": "MITx resources"},
]

report = analyze_question(
    question="What is the full title of MIT course 18.05?",
    expected_pages=[1, 34],
    results=results,
    k=3,
)

print("\nERROR ANALYSIS TEST")
print("=" * 45)
for key, value in report.items():
    print(f"{key}: {value}")

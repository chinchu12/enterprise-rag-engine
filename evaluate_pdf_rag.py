
import json
from pathlib import Path

from pdf_rag import answer_pdf_question
from vector_store import client


# Load our evaluation questions
EVAL_FILE = (
    Path(__file__).parent
    / "evaluations"
    / "pdf_eval_cases.json"
)


def evaluate_case(test_case):

    question = test_case["question"]

    print(f"\nQuestion: {question}")

    # Generate an answer using our complete RAG pipeline
    answer = answer_pdf_question(question)

    print(f"AI Answer: {answer}")

    if test_case["answerable"]:

        # Separate the answer from the source list
        answer_text, _, sources = answer.partition(
            "Retrieved sources:"
        )

        # Check expected keywords in the answer
        keywords = test_case["expected_keywords"]

        keyword_check = all(
            keyword.lower() in answer_text.lower()
            for keyword in keywords
        )

        # Check the expected PDF source
        source_check = (
            test_case["expected_source"] in sources
        )

        # Check the expected page
        page_check = (
            f"Page {test_case['expected_page']}"
            in sources
        )

        passed = (
            keyword_check
            and source_check
            and page_check
        )

    else:
        # The AI should refuse unsupported questions
        expected = test_case["expected_answer"]

        passed = answer.strip() == expected

    print("Result:", "PASS" if passed else "FAIL")

    return passed


def run_evaluation():

    with open(EVAL_FILE, encoding="utf-8") as file:
        data = json.load(file)

    test_cases = data["test_cases"]

    passed = 0

    print("=" * 45)
    print("ENTERPRISE RAG EVALUATION")
    print("=" * 45)

    for test_case in test_cases:

        if evaluate_case(test_case):
            passed += 1

    total = len(test_cases)

    score = passed / total if total else 0

    print("\n" + "=" * 45)
    print("FINAL EVALUATION RESULTS")
    print("=" * 45)

    print(f"Tests passed: {passed}/{total}")
    print(f"Pass rate: {score:.0%}")


if __name__ == "__main__":
    try:
        run_evaluation()
    finally:
        client.close()

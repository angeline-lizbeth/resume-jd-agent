
import json
import sys
from pathlib import Path

# Make the project root accessible to Python imports.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.skill_matcher import calculate_skill_gap
from src.schemas import InterviewPrep


DATASET_PATH = PROJECT_ROOT / "eval" / "dataset" / "eval_cases.json"


def load_evaluation_dataset():
    """Load evaluation cases from the JSON dataset."""
    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def evaluate_skill_match(case):
    """Compare actual skill-match score with expected ground truth."""
    result = calculate_skill_gap(
        resume_skills=case["resume_skills"],
        required_skills=case["required_skills"],
        preferred_skills=case.get("preferred_skills", []),
    )

    actual_score = result["match_percentage"]
    expected_score = case["expected_match_percentage"]

    passed = actual_score == expected_score

    return {
        "case_id": case["case_id"],
        "expected_score": expected_score,
        "actual_score": actual_score,
        "passed": passed,
        "missing_skills": result["missing_skills"],
    }


def validate_structured_output():
    """Check that interview-question output follows the Pydantic schema."""

    sample_output = {
        "questions": [
            {
                "skill": "Django",
                "question": "How do you create a Django project?",
                "question_type": "Technical",
                "expected_answer_points": [
                    "Use django-admin startproject",
                    "Configure settings.py",
                ],
                "reason": "Django is a required skill missing from the resume.",
            }
        ]
    }

    try:
        validated_output = InterviewPrep.model_validate(sample_output)

        return {
            "check": "Pydantic structured output validation",
            "passed": True,
            "validated_question_count": len(validated_output.questions),
            "error": None,
        }

    except Exception as error:
        return {
            "check": "Pydantic structured output validation",
            "passed": False,
            "validated_question_count": 0,
            "error": str(error),
        }


def main():
    print("\n========== RESUME vs JD AGENT EVALUATION ==========\n")

    cases = load_evaluation_dataset()

    skill_results = []

    for case in cases:
        result = evaluate_skill_match(case)
        skill_results.append(result)

        status = "PASS" if result["passed"] else "FAIL"

        print(f"Case: {result['case_id']}")
        print(f"Expected score: {result['expected_score']}%")
        print(f"Actual score:   {result['actual_score']}%")
        print(f"Missing skills: {result['missing_skills']}")
        print(f"Status:         {status}")
        print("-" * 50)

    structured_result = validate_structured_output()

    print("\nSTRUCTURED OUTPUT VALIDATION")
    print(f"Check: {structured_result['check']}")
    print(f"Status: {'PASS' if structured_result['passed'] else 'FAIL'}")
    print(
        "Validated questions:",
        structured_result["validated_question_count"],
    )

    if structured_result["error"]:
        print("Error:", structured_result["error"])

    total_checks = len(skill_results) + 1
    passed_checks = sum(
        result["passed"] for result in skill_results
    ) + int(structured_result["passed"])

    print("\n========== EVALUATION SUMMARY ==========")
    print(f"Total checks:  {total_checks}")
    print(f"Passed:        {passed_checks}")
    print(f"Failed:        {total_checks - passed_checks}")

    if passed_checks == total_checks:
        print("\nOverall result: ALL CHECKS PASSED")
        return 0

    print("\nOverall result: SOME CHECKS FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(main())

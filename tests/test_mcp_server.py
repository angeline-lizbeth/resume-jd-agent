
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from src.agent.mcp_server import (
    compute_skill_overlap,
    save_prep_sheet,
)


class TestMCPServer(unittest.TestCase):

    def test_compute_skill_overlap(self):
        result = compute_skill_overlap(
            resume_skills=["Python", "SQL", "Git"],
            required_skills=[
                "Python", "SQL", "Django", "Git"
            ],
            preferred_skills=["Flask"],
        )

        self.assertEqual(result["total_required_skills"], 4)
        self.assertEqual(result["matched_skill_count"], 3)
        self.assertEqual(result["match_percentage"], 75.0)
        self.assertEqual(result["missing_skills"], ["django"])

    def test_save_prep_sheet(self):
        analysis = {
            "match_percentage": 75.0,
            "matched_skills": ["python", "sql", "git"],
            "missing_skills": ["django"],
        }

        questions = [
            {
                "skill": "Django",
                "question": "What is Django?",
            }
        ]

        result = save_prep_sheet(
            candidate_id="TEST_001",
            job_title="Junior Python Developer",
            analysis_result=analysis,
            interview_questions=questions,
        )

        output_file = Path(
            "data/processed/prep_sheets/TEST_001_prep.json"
        )

        self.assertIn("saved successfully", result)
        self.assertTrue(output_file.exists())

        with output_file.open(encoding="utf-8") as file:
            saved_data = json.load(file)

        self.assertEqual(
            saved_data["candidate_id"], "TEST_001"
        )
        self.assertEqual(
            saved_data["analysis_result"]["match_percentage"],
            75.0,
        )

        output_file.unlink()


if __name__ == "__main__":
    unittest.main()

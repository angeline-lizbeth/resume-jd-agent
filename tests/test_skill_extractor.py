
import unittest
from pathlib import Path
from unittest.mock import patch

from src.document_parser import extract_text
from src.skill_extractor import (
    extract_resume_skills,
    extract_jd_skills,
)
from src.schemas import ResumeSkills, JobDescriptionSkills


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESUME_PATH = (
    PROJECT_ROOT / "data" / "samples" / "resumes" / "resume_001.txt"
)

JD_PATH = (
    PROJECT_ROOT / "data" / "samples" / "job_descriptions" / "jd_001.txt"
)


class TestSkillExtractor(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Read sample documents once before running tests.
        cls.resume_text = extract_text(RESUME_PATH)
        cls.jd_text = extract_text(JD_PATH)

    @patch("src.skill_extractor.resume_extractor")
    def test_resume_skill_extraction(self, mock_extractor):

        # Mock the Qwen response.
        mock_extractor.invoke.return_value = ResumeSkills(
            skills=[
                "Python",
                "Java",
                "SQL",
                "MySQL",
                "Flask"
            ]
        )

        result = extract_resume_skills(self.resume_text)

        self.assertIsNotNone(result)
        self.assertIn("Python", result.skills)
        mock_extractor.invoke.assert_called_once()

    @patch("src.skill_extractor.jd_extractor")
    def test_jd_skill_extraction(self, mock_extractor):

        # Mock the Qwen response.
        mock_extractor.invoke.return_value = JobDescriptionSkills(
            required_skills=[
                "Python",
                "SQL",
                "MySQL",
                "Django",
                "REST API",
                "Git",
                "Docker",
                "AWS",
                "Unit Testing"
            ],
            preferred_skills=[
                "Flask",
                "Pandas",
                "NumPy"
            ]
        )

        result = extract_jd_skills(self.jd_text)

        self.assertIsNotNone(result)
        self.assertIn("Python", result.required_skills)
        self.assertIn("Django", result.required_skills)
        self.assertIn("Flask", result.preferred_skills)
        mock_extractor.invoke.assert_called_once()

    def test_empty_resume(self):
        with self.assertRaises(ValueError):
            extract_resume_skills("")

    def test_empty_job_description(self):
        with self.assertRaises(ValueError):
            extract_jd_skills("")


if __name__ == "__main__":
    unittest.main()

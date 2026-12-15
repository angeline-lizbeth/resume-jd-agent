import unittest
from pathlib import Path

from src.document_parser import extract_text
from src.skill_extractor import (
    extract_resume_skills,
    extract_jd_skills,
)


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
        cls.resume_text = extract_text(RESUME_PATH)
        cls.jd_text = extract_text(JD_PATH)

    def test_resume_skill_extraction(self):
        result = extract_resume_skills(self.resume_text)

        print("\nResume skills:", result.skills)

        self.assertIsNotNone(result)
        self.assertIn("Python", result.skills)

    def test_jd_skill_extraction(self):
        result = extract_jd_skills(self.jd_text)

        print("\nRequired skills:", result.required_skills)
        print("Preferred skills:", result.preferred_skills)

        self.assertIsNotNone(result)
        self.assertIn("Python", result.required_skills)
        self.assertIn("Django", result.required_skills)
        self.assertIn("Flask", result.preferred_skills)

    def test_empty_resume(self):
        with self.assertRaises(ValueError):
            extract_resume_skills("")

    def test_empty_job_description(self):
        with self.assertRaises(ValueError):
            extract_jd_skills("")


if __name__ == "__main__":
    unittest.main()
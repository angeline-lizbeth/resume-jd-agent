import unittest
from pathlib import Path

from src.pipeline import analyze_resume


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESUME_PATH = (
    PROJECT_ROOT / "data" / "samples" / "resumes" / "resume_001.txt"
)

JD_PATH = (
    PROJECT_ROOT / "data" / "samples" / "job_descriptions" / "jd_001.txt"
)


class TestPipeline(unittest.TestCase):

    def test_complete_analysis(self):
        result = analyze_resume(RESUME_PATH, JD_PATH)

        print("\nComplete Pipeline Result:")
        print(result)

        self.assertIn("resume_skills", result)
        self.assertIn("required_skills", result)
        self.assertIn("matched_skills", result)
        self.assertIn("missing_skills", result)

        self.assertEqual(result["total_required_skills"], 9)
        self.assertEqual(result["matched_skill_count"], 5)
        self.assertEqual(result["match_percentage"], 55.56)


if __name__ == "__main__":
    unittest.main()
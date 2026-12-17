
import unittest
from pathlib import Path
from unittest.mock import patch

from src.pipeline import analyze_resume
from src.schemas import ResumeSkills, JobDescriptionSkills


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESUME_PATH = (
    PROJECT_ROOT / "data" / "samples" / "resumes" / "resume_001.txt"
)

JD_PATH = (
    PROJECT_ROOT / "data" / "samples" / "job_descriptions" / "jd_001.txt"
)


class TestPipeline(unittest.TestCase):

    @patch("src.pipeline.extract_jd_skills")
    @patch("src.pipeline.extract_resume_skills")
    def test_complete_analysis(
        self,
        mock_resume_skills,
        mock_jd_skills
    ):

        # Simulate resume skill extraction
        mock_resume_skills.return_value = ResumeSkills(
            skills=[
                "Python",
                "Java",
                "SQL",
                "MySQL",
                "Flask",
                "REST API",
                "Git",
                "HTML",
                "CSS",
                "Pandas",
                "NumPy",
                "Machine Learning"
            ]
        )

        # Simulate job description skill extraction
        mock_jd_skills.return_value = JobDescriptionSkills(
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

        # Run the actual pipeline
        result = analyze_resume(RESUME_PATH, JD_PATH)

        print("\nComplete Pipeline Result:")
        print(result)

        # Verify output
        self.assertIn("resume_skills", result)
        self.assertIn("required_skills", result)
        self.assertIn("matched_skills", result)
        self.assertIn("missing_skills", result)

        self.assertEqual(result["total_required_skills"], 9)
        self.assertEqual(result["matched_skill_count"], 5)
        self.assertEqual(result["match_percentage"], 55.56)

        # Verify that both extraction functions were called
        mock_resume_skills.assert_called_once()
        mock_jd_skills.assert_called_once()


if __name__ == "__main__":
    unittest.main()

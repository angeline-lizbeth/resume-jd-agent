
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

    @patch("src.pipeline.compare_skill_semantics")
    @patch("src.pipeline.extract_jd_skills")
    @patch("src.pipeline.extract_resume_skills")
    def test_complete_analysis(
        self,
        mock_resume_skills,
        mock_jd_skills,
        mock_semantic_matches,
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
                "Machine Learning",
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
                "Unit Testing",
            ],
            preferred_skills=[
                "Flask",
                "Pandas",
                "NumPy",
            ],
        )

        # Simulate semantic comparison
        mock_semantic_matches.return_value = [
            {
                "job_skill": "Django",
                "closest_resume_skill": "Python",
                "similarity_percent": 53.7,
                "requires_review": False,
            },
            {
                "job_skill": "Docker",
                "closest_resume_skill": "CSS",
                "similarity_percent": 45.31,
                "requires_review": False,
            },
        ]

        # Run the actual pipeline
        result = analyze_resume(RESUME_PATH, JD_PATH)

        print("\nComplete Pipeline Result:")
        print(result)

        # Verify output fields
        self.assertIn("resume_skills", result)
        self.assertIn("required_skills", result)
        self.assertIn("matched_skills", result)
        self.assertIn("missing_skills", result)
        self.assertIn("semantic_matches", result)

        # Verify deterministic scoring
        self.assertEqual(result["total_required_skills"], 9)
        self.assertEqual(result["matched_skill_count"], 5)
        self.assertEqual(result["match_percentage"], 55.56)

        # Verify semantic matching
        self.assertEqual(len(result["semantic_matches"]), 2)
        self.assertEqual(
            result["semantic_matches"][0]["job_skill"],
            "Django",
        )
        self.assertEqual(
            result["semantic_matches"][0]["closest_resume_skill"],
            "Python",
        )

        # Verify all functions were called
        mock_resume_skills.assert_called_once()
        mock_jd_skills.assert_called_once()
        mock_semantic_matches.assert_called_once_with(
            resume_skills=mock_resume_skills.return_value.skills,
            job_skills=mock_jd_skills.return_value.required_skills,
        )


if __name__ == "__main__":
    unittest.main()

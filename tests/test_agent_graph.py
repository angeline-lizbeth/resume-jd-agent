
import unittest
from unittest.mock import patch

from src.agent.graph import run_resume_agent
from src.schemas import (
    ResumeSkills,
    JobDescriptionSkills,
    InterviewPrep,
    InterviewQuestion,
)


class TestResumeAgentGraph(unittest.TestCase):

    @patch("src.agent.graph.generate_interview_questions")
    @patch("src.agent.graph.extract_jd_skills")
    @patch("src.agent.graph.extract_resume_skills")
    def test_complete_workflow(
        self,
        mock_resume,
        mock_jd,
        mock_questions,
    ):
        mock_resume.return_value = ResumeSkills(
            skills=["Python", "SQL", "Git"]
        )

        mock_jd.return_value = JobDescriptionSkills(
            required_skills=["Python", "SQL", "Django", "Git"],
            preferred_skills=["Flask"],
        )

        mock_questions.return_value = InterviewPrep(
            questions=[
                InterviewQuestion(
                    skill="Django",
                    question="What is Django?",
                    question_type="Technical",
                    expected_answer_points=[
                        "Python web framework",
                        "Supports rapid development",
                    ],
                    reason="Django is missing from the resume.",
                )
            ]
        )

        result = run_resume_agent(
            resume_path="data/samples/resumes/resume_001.txt",
            jd_path="data/samples/job_descriptions/jd_001.txt",
            job_title="Junior Python Developer",
            number_of_questions=1,
        )

        self.assertEqual(result["total_required_skills"], 4)
        self.assertEqual(result["matched_skill_count"], 3)
        self.assertEqual(result["missing_skills"], ["django"])
        self.assertEqual(result["match_percentage"], 75.0)
        self.assertEqual(len(result["interview_questions"]), 1)

        mock_resume.assert_called_once()
        mock_jd.assert_called_once()
        mock_questions.assert_called_once()


if __name__ == "__main__":
    unittest.main()

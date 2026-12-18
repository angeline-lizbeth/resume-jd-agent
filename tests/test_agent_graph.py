
import unittest
from unittest.mock import patch, AsyncMock

from src.agent.graph import run_resume_agent
from src.schemas import (
    ResumeSkills,
    JobDescriptionSkills,
    InterviewPrep,
    InterviewQuestion,
)


class TestResumeAgentGraph(unittest.TestCase):

    @patch("src.agent.graph.get_custom_mcp_tools")
    @patch("src.agent.graph.compare_skill_semantics")
    @patch("src.agent.graph.generate_interview_questions")
    @patch("src.agent.graph.extract_jd_skills")
    @patch("src.agent.graph.extract_resume_skills")
    def test_complete_workflow(
        self,
        mock_resume,
        mock_jd,
        mock_questions,
        mock_semantic,
        mock_mcp_tools,
    ):

        # Mock resume skill extraction.
        mock_resume.return_value = ResumeSkills(
            skills=["Python", "SQL", "Git"]
        )

        # Mock job description skill extraction.
        mock_jd.return_value = JobDescriptionSkills(
            required_skills=[
                "Python", "SQL", "Django", "Git"
            ],
            preferred_skills=["Flask"],
        )

        # Mock interview question generation.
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

        # Mock semantic matching.
        mock_semantic.return_value = [
            {
                "job_skill": "Django",
                "closest_resume_skill": "Python",
                "similarity_percent": 78.5,
                "requires_review": True,
            }
        ]

        # Mock the MCP skill-overlap tool.
        compute_tool = AsyncMock()

        compute_tool.ainvoke.return_value = {
            "total_required_skills": 4,
            "matched_skill_count": 3,
            "matched_skills": ["git", "python", "sql"],
            "missing_skills": ["django"],
            "match_percentage": 75.0,
            "matched_preferred_skills": [],
            "missing_preferred_skills": ["flask"],
        }

        # Mock the MCP save-prep-sheet tool.
        save_tool = AsyncMock()

        save_tool.ainvoke.return_value = (
            "Preparation sheet saved successfully."
        )

        mock_mcp_tools.return_value = (
            compute_tool,
            save_tool,
        )

        # Run the complete agent.
        result = run_resume_agent(
            resume_path="data/samples/resumes/resume_001.txt",
            jd_path="data/samples/job_descriptions/jd_001.txt",
            job_title="Junior Python Developer",
            number_of_questions=1,
        )

        # Verify deterministic skill analysis.
        self.assertEqual(result["total_required_skills"], 4)
        self.assertEqual(result["matched_skill_count"], 3)
        self.assertEqual(result["missing_skills"], ["django"])
        self.assertEqual(result["match_percentage"], 75.0)

        # Verify semantic matching.
        self.assertEqual(len(result["semantic_matches"]), 1)

        self.assertEqual(
            result["semantic_matches"][0]["job_skill"],
            "Django",
        )

        self.assertEqual(
            result["semantic_matches"][0]["closest_resume_skill"],
            "Python",
        )

        self.assertEqual(
            result["semantic_matches"][0]["similarity_percent"],
            78.5,
        )

        self.assertTrue(
            result["semantic_matches"][0]["requires_review"]
        )

        # Verify semantic matching does not change exact match percentage.
        self.assertEqual(result["match_percentage"], 75.0)

        # Verify generated interview questions.
        self.assertEqual(len(result["interview_questions"]), 1)

        # Verify saved preparation sheet result.
        self.assertIn(
            "saved successfully",
            result["prep_sheet_path"],
        )

        # Verify extraction and generation functions.
        mock_resume.assert_called_once()
        mock_jd.assert_called_once()
        mock_questions.assert_called_once()
        mock_semantic.assert_called_once()

        # Verify both MCP tools were called.
        compute_tool.ainvoke.assert_awaited_once()
        save_tool.ainvoke.assert_awaited_once()

        # Verify semantic results were included in the saved sheet.
        save_arguments = save_tool.ainvoke.await_args.args[0]

        self.assertIn(
            "semantic_matches",
            save_arguments["analysis_result"],
        )

        self.assertEqual(
            len(save_arguments["analysis_result"]["semantic_matches"]),
            1,
        )


if __name__ == "__main__":
    unittest.main()

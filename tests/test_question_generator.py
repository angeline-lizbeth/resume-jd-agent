
import json
import unittest
from unittest.mock import patch, MagicMock

from src.question_generator import generate_interview_questions


class TestQuestionGenerator(unittest.TestCase):

    @patch("src.question_generator.urllib.request.urlopen")
    def test_generate_questions(self, mock_urlopen):
        mock_response = MagicMock()

        mock_response.read.return_value = json.dumps({
            "message": {
                "content": json.dumps({
                    "questions": [
                        {
                            "skill": "Django",
                            "question": "How do you create a Django project?",
                            "question_type": "Technical",
                            "expected_answer_points": [
                                "Use django-admin startproject",
                                "Configure settings.py"
                            ],
                            "reason": "Django is missing from the resume."
                        },
                        {
                            "skill": "Docker",
                            "question": "How does Docker help application deployment?",
                            "question_type": "Practical",
                            "expected_answer_points": [
                                "Packages applications and dependencies",
                                "Provides consistent environments"
                            ],
                            "reason": "Docker is missing from the resume."
                        }
                    ]
                })
            }
        }).encode("utf-8")

        mock_urlopen.return_value.__enter__.return_value = mock_response

        result = generate_interview_questions(
            job_title="Junior Python Developer",
            matched_skills=["Python", "SQL"],
            missing_skills=["Django", "Docker"],
            number_of_questions=2
        )

        self.assertEqual(len(result.questions), 2)
        self.assertEqual(result.questions[0].skill, "Django")
        self.assertEqual(result.questions[1].skill, "Docker")

    def test_empty_job_title(self):
        with self.assertRaises(ValueError):
            generate_interview_questions(
                job_title="",
                matched_skills=["Python"],
                missing_skills=["Django"]
            )

    def test_empty_skills(self):
        with self.assertRaises(ValueError):
            generate_interview_questions(
                job_title="Junior Python Developer",
                matched_skills=[],
                missing_skills=[]
            )

    def test_invalid_question_count(self):
        with self.assertRaises(ValueError):
            generate_interview_questions(
                job_title="Junior Python Developer",
                matched_skills=["Python"],
                missing_skills=["Django"],
                number_of_questions=0
            )


if __name__ == "__main__":
    unittest.main()

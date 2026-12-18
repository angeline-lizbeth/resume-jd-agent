
import unittest
from unittest.mock import patch

from src.semantic_matcher import (
    cosine_similarity,
    compare_skill_semantics,
)


class TestSemanticMatcher(unittest.TestCase):

    def test_cosine_similarity_identical_vectors(self):
        result = cosine_similarity([1, 0], [1, 0])
        self.assertAlmostEqual(result, 1.0)

    def test_cosine_similarity_perpendicular_vectors(self):
        result = cosine_similarity([1, 0], [0, 1])
        self.assertAlmostEqual(result, 0.0)

    def test_cosine_similarity_different_dimensions(self):
        with self.assertRaises(ValueError):
            cosine_similarity([1, 0], [1, 0, 1])

    @patch("src.semantic_matcher.OllamaEmbeddings")
    def test_semantic_comparison(self, mock_embeddings):

        mock_embeddings.return_value.embed_documents.return_value = [
            [1, 0],  # Python
            [0.9, 0.1],  # Django
        ]

        result = compare_skill_semantics(
            resume_skills=["Python"],
            job_skills=["Django"],
        )

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["job_skill"], "Django")
        self.assertEqual(result[0]["closest_resume_skill"], "Python")
        self.assertTrue(result[0]["requires_review"])

    def test_empty_resume_skills(self):

        result = compare_skill_semantics(
            resume_skills=[],
            job_skills=["Python", "Django"],
        )

        self.assertEqual(len(result), 2)
        self.assertIsNone(result[0]["closest_resume_skill"])
        self.assertEqual(result[0]["similarity_percent"], 0.0)

    def test_empty_job_skills(self):

        result = compare_skill_semantics(
            resume_skills=["Python"],
            job_skills=[],
        )

        self.assertEqual(result, [])


if __name__ == "__main__":
    unittest.main()

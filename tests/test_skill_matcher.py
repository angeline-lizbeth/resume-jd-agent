import unittest

from src.skill_matcher import (
    normalize_skill,
    calculate_skill_gap,
)


class TestSkillMatcher(unittest.TestCase):

    def setUp(self):
        self.resume_skills = [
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

        self.required_skills = [
            "Python",
            "SQL",
            "MySQL",
            "Django",
            "REST API",
            "Git",
            "Docker",
            "AWS",
            "Unit Testing",
        ]

        self.preferred_skills = [
            "Flask",
            "Pandas",
            "NumPy",
        ]

    def test_skill_normalization(self):
        self.assertEqual(normalize_skill("REST APIs"), "rest api")
        self.assertEqual(normalize_skill(" Python "), "python")
        self.assertEqual(normalize_skill("AWS"), "aws")

    def test_match_percentage(self):
        result = calculate_skill_gap(
            self.resume_skills,
            self.required_skills,
            self.preferred_skills,
        )

        self.assertEqual(result["total_required_skills"], 9)
        self.assertEqual(result["matched_skill_count"], 5)
        self.assertEqual(result["match_percentage"], 55.56)

    def test_matched_skills(self):
        result = calculate_skill_gap(
            self.resume_skills,
            self.required_skills,
        )

        self.assertEqual(
            set(result["matched_skills"]),
            {"python", "sql", "mysql", "rest api", "git"},
        )

    def test_missing_skills(self):
        result = calculate_skill_gap(
            self.resume_skills,
            self.required_skills,
        )

        self.assertEqual(
            set(result["missing_skills"]),
            {"django", "docker", "aws", "unit testing"},
        )

    def test_preferred_skills(self):
        result = calculate_skill_gap(
            self.resume_skills,
            self.required_skills,
            self.preferred_skills,
        )

        self.assertEqual(
            set(result["matched_preferred_skills"]),
            {"flask", "pandas", "numpy"},
        )

    def test_empty_required_skills(self):
        with self.assertRaises(ValueError):
            calculate_skill_gap(
                self.resume_skills,
                [],
            )


if __name__ == "__main__":
    unittest.main()
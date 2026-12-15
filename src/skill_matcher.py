from typing import Any


# Map alternative skill names to a common canonical name.
SKILL_ALIASES = {
    "rest apis": "rest api",
    "restful api": "rest api",
    "restful apis": "rest api",
    "structured query language": "sql",
    "amazon web services": "aws",
    "unit testing": "unit testing",
    "unit tests": "unit testing",
    "pandas library": "pandas",
    "numpy library": "numpy",
}


def normalize_skill(skill: str) -> str:
    """
    Normalize skill names for consistent comparison.
    """

    normalized = " ".join(skill.lower().strip().split())

    return SKILL_ALIASES.get(normalized, normalized)


def calculate_skill_gap(
    resume_skills: list[str],
    required_skills: list[str],
    preferred_skills: list[str] | None = None,
) -> dict[str, Any]:
    """
    Compare resume skills against required and preferred JD skills.

    The match percentage is calculated using required skills only.
    """

    if not resume_skills:
        resume_set = set()
    else:
        resume_set = {
            normalize_skill(skill)
            for skill in resume_skills
            if skill.strip()
        }

    required_set = {
        normalize_skill(skill)
        for skill in required_skills
        if skill.strip()
    }

    preferred_set = {
        normalize_skill(skill)
        for skill in (preferred_skills or [])
        if skill.strip()
    }

    if not required_set:
        raise ValueError("Job description must contain required skills.")

    matched = sorted(resume_set & required_set)
    missing = sorted(required_set - resume_set)

    total_required = len(required_set)
    matched_count = len(matched)

    match_percentage = round(
        (matched_count / total_required) * 100, 2
    )

    matched_preferred = sorted(resume_set & preferred_set)
    missing_preferred = sorted(preferred_set - resume_set)

    return {
        "total_required_skills": total_required,
        "matched_skill_count": matched_count,
        "matched_skills": matched,
        "missing_skills": missing,
        "match_percentage": match_percentage,
        "matched_preferred_skills": matched_preferred,
        "missing_preferred_skills": missing_preferred,
    }
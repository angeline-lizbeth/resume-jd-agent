from pathlib import Path

from src.document_parser import extract_text
from src.skill_extractor import (
    extract_resume_skills,
    extract_jd_skills,
)
from src.skill_matcher import calculate_skill_gap


def analyze_resume(
    resume_path: str | Path,
    jd_path: str | Path,
) -> dict:
    """
    Run the complete resume versus job description analysis.
    """

    # Step 1: Extract document text
    resume_text = extract_text(resume_path)
    jd_text = extract_text(jd_path)

    # Step 2: Extract skills using the LLM
    resume_result = extract_resume_skills(resume_text)
    jd_result = extract_jd_skills(jd_text)

    # Step 3: Calculate skill gap deterministically
    gap_result = calculate_skill_gap(
        resume_skills=resume_result.skills,
        required_skills=jd_result.required_skills,
        preferred_skills=jd_result.preferred_skills,
    )

    # Step 4: Combine the results
    return {
        "resume_skills": resume_result.skills,
        "required_skills": jd_result.required_skills,
        "preferred_skills": jd_result.preferred_skills,
        **gap_result,
    }
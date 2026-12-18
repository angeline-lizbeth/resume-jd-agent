
from pathlib import Path

from src.document_parser import extract_text
from src.skill_extractor import (
    extract_resume_skills,
    extract_jd_skills,
)
from src.skill_matcher import calculate_skill_gap
from src.semantic_matcher import compare_skill_semantics


def analyze_resume(
    resume_path: str | Path,
    jd_path: str | Path,
) -> dict:
    """
    Run complete resume versus job description analysis.

    Includes:
    1. Document text extraction
    2. LLM-based skill extraction
    3. Deterministic skill-gap calculation
    4. Semantic skill comparison using Ollama embeddings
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

    # Step 4: Compare skills semantically using local embeddings
    semantic_matches = compare_skill_semantics(
        resume_skills=resume_result.skills,
        job_skills=jd_result.required_skills,
    )

    # Step 5: Combine all results
    return {
        "resume_skills": resume_result.skills,
        "required_skills": jd_result.required_skills,
        "preferred_skills": jd_result.preferred_skills,
        **gap_result,
        "semantic_matches": semantic_matches,
    }

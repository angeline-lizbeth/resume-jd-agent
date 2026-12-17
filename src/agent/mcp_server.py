
import json
import re
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from src.skill_matcher import calculate_skill_gap


# Create the MCP server
mcp = FastMCP("resume-prep-tools")


@mcp.tool()
def compute_skill_overlap(
    resume_skills: list[str],
    required_skills: list[str],
    preferred_skills: list[str] | None = None,
) -> dict:
    """
    Calculate matched and missing skills between a resume
    and a job description.
    """
    result = calculate_skill_gap(
        resume_skills=resume_skills,
        required_skills=required_skills,
        preferred_skills=preferred_skills or [],
    )

    return result


@mcp.tool()
def save_prep_sheet(
    candidate_id: str,
    job_title: str,
    analysis_result: dict,
    interview_questions: list[dict],
) -> str:
    """
    Save resume analysis and interview questions as a JSON file.
    """
    if not candidate_id.strip():
        raise ValueError("Candidate ID cannot be empty.")

    if not job_title.strip():
        raise ValueError("Job title cannot be empty.")

    # Keep the filename safe
    safe_candidate_id = re.sub(
        r"[^a-zA-Z0-9_-]", "_", candidate_id
    )

    output_dir = Path("data/processed/prep_sheets")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / f"{safe_candidate_id}_prep.json"

    prep_data = {
        "candidate_id": candidate_id,
        "job_title": job_title,
        "analysis_result": analysis_result,
        "interview_questions": interview_questions,
    }

    with output_file.open("w", encoding="utf-8") as file:
        json.dump(prep_data, file, indent=4, ensure_ascii=False)

    return f"Preparation sheet saved successfully: {output_file}"


if __name__ == "__main__":
    mcp.run(transport="stdio")

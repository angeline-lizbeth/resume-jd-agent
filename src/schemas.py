from pydantic import BaseModel, Field


class ResumeSkills(BaseModel):
    """Skills identified from a candidate's resume."""

    skills: list[str] = Field(
        description=(
            "Technical skills explicitly mentioned in the resume, "
            "including programming languages, frameworks, databases, "
            "tools, libraries, and relevant technical concepts."
        )
    )


class JobDescriptionSkills(BaseModel):
    """Skills identified from a job description."""

    required_skills: list[str] = Field(
        description="Skills explicitly listed as required or mandatory."
    )

    preferred_skills: list[str] = Field(
        description="Skills explicitly listed as preferred, optional, or desirable."
    )
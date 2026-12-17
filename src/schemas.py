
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
        description=(
            "Skills explicitly listed as preferred, optional, "
            "or desirable."
        )
    )


class InterviewQuestion(BaseModel):
    """One targeted interview question."""

    skill: str = Field(
        description="The technical skill being tested."
    )

    question: str = Field(
        description="The interview question."
    )

    question_type: str = Field(
        description="The type: Technical, Practical, or Scenario-based."
    )

    expected_answer_points: list[str] = Field(
        description="Important points expected in a good answer."
    )

    reason: str = Field(
        description="Why this question is relevant to the candidate."
    )


class InterviewPrep(BaseModel):
    """Complete interview preparation output."""

    questions: list[InterviewQuestion] = Field(
        min_length=1,
        description="A non-empty list of targeted interview questions."
    )

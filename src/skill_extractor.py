from langchain_ollama import ChatOllama

from src.schemas import ResumeSkills, JobDescriptionSkills


# Initialize Qwen3 locally with optimized settings
llm = ChatOllama(
    model="qwen3:4b",
    temperature=0,
    reasoning=False,
    num_ctx=8192,
    num_predict=256,
    keep_alive="5m",
)

# Structured-output extractors
resume_extractor = llm.with_structured_output(ResumeSkills)
jd_extractor = llm.with_structured_output(JobDescriptionSkills)


def extract_resume_skills(resume_text: str) -> ResumeSkills:
    """Extract technical skills explicitly mentioned in a resume."""

    if not resume_text.strip():
        raise ValueError("Resume text cannot be empty.")

    prompt = f"""Extract technical skills explicitly mentioned in this resume.

Include programming languages, frameworks, databases, libraries,
tools and technical concepts from all sections.

Rules:
- Do not invent skills or make assumptions.
- Exclude soft skills and personality traits.
- Use short, clear skill names.
- Remove duplicates.

RESUME:
{resume_text}
"""

    return resume_extractor.invoke(prompt)


def extract_jd_skills(jd_text: str) -> JobDescriptionSkills:
    """Extract required and preferred skills from a job description."""

    if not jd_text.strip():
        raise ValueError("Job description text cannot be empty.")

    prompt = f"""Extract technical skills from this job description.

Rules:
- Put mandatory skills in required_skills.
- Put optional, preferred or desirable skills in preferred_skills.
- Do not invent skills.
- Exclude soft skills and general responsibilities.
- Do not duplicate skills across the two lists.
- Use short, clear skill names.
- Return an empty list when a category has no skills.

JOB DESCRIPTION:
{jd_text}
"""

    return jd_extractor.invoke(prompt)
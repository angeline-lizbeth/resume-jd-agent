from langchain_ollama import ChatOllama

from src.schemas import ResumeSkills, JobDescriptionSkills


# Initialize the local Ollama model
llm = ChatOllama(
    model="qwen3:4b",
    temperature=0,
)


# Create structured-output extractors
resume_extractor = llm.with_structured_output(ResumeSkills)

jd_extractor = llm.with_structured_output(JobDescriptionSkills)


def extract_resume_skills(resume_text: str) -> ResumeSkills:
    """
    Identify technical skills explicitly mentioned in a resume.
    """

    if not resume_text.strip():
        raise ValueError("Resume text cannot be empty.")

    prompt = f"""
    You are a technical resume skill extraction assistant.

    Identify the technical skills explicitly mentioned in the resume.

    Instructions:
    1. Extract programming languages, frameworks, databases,
       libraries, tools, and technical concepts.
    2. Include skills mentioned in the summary, skills section,
       projects, internships, and work experience.
    3. Do not invent skills or make assumptions.
    4. Do not include soft skills or general personality traits.
    5. Return each skill as a short, clear skill name.
    6. Avoid duplicate skills.

    RESUME:
    {resume_text}
    """

    return resume_extractor.invoke(prompt)


def extract_jd_skills(jd_text: str) -> JobDescriptionSkills:
    """
    Identify required and preferred skills from a job description.
    """

    if not jd_text.strip():
        raise ValueError("Job description text cannot be empty.")

    prompt = f"""
    You are a job description skill extraction assistant.

    Identify the technical skills mentioned in the job description.

    Instructions:
    1. Put mandatory or required skills in required_skills.
    2. Put preferred, optional, or desirable skills in preferred_skills.
    3. Do not invent skills.
    4. Do not include soft skills or general responsibilities.
    5. Do not place a skill in both lists.
    6. Return each skill as a short, clear skill name.
    7. If a category has no skills, return an empty list.

    JOB DESCRIPTION:
    {jd_text}
    """

    return jd_extractor.invoke(prompt)
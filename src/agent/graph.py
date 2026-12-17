
from pathlib import Path
from typing import TypedDict

from langgraph.graph import StateGraph, START, END

from src.document_parser import extract_text
from src.skill_extractor import (
    extract_resume_skills,
    extract_jd_skills,
)
from src.skill_matcher import calculate_skill_gap
from src.question_generator import generate_interview_questions


# --------------------------------------------------
# 1. Define the shared state
# --------------------------------------------------

class ResumeAgentState(TypedDict, total=False):
    resume_path: str
    jd_path: str
    job_title: str
    number_of_questions: int

    resume_skills: list[str]
    required_skills: list[str]
    preferred_skills: list[str]

    total_required_skills: int
    matched_skill_count: int
    matched_skills: list[str]
    missing_skills: list[str]
    match_percentage: float

    matched_preferred_skills: list[str]
    missing_preferred_skills: list[str]

    interview_questions: list


# --------------------------------------------------
# 2. Node 1: Extract skills
# --------------------------------------------------

def extract_skills_node(state: ResumeAgentState) -> dict:

    # Read the resume and job description
    resume_text = extract_text(state["resume_path"])
    jd_text = extract_text(state["jd_path"])

    # Extract skills using Qwen
    resume_result = extract_resume_skills(resume_text)
    jd_result = extract_jd_skills(jd_text)

    return {
        "resume_skills": resume_result.skills,
        "required_skills": jd_result.required_skills,
        "preferred_skills": jd_result.preferred_skills,
    }


# --------------------------------------------------
# 3. Node 2: Calculate skill gap
# --------------------------------------------------

def score_gap_node(state: ResumeAgentState) -> dict:

    result = calculate_skill_gap(
        resume_skills=state["resume_skills"],
        required_skills=state["required_skills"],
        preferred_skills=state["preferred_skills"],
    )

    return result


# --------------------------------------------------
# 4. Node 3: Generate interview questions
# --------------------------------------------------

def generate_questions_node(state: ResumeAgentState) -> dict:

    result = generate_interview_questions(
        job_title=state["job_title"],
        matched_skills=state["matched_skills"],
        missing_skills=state["missing_skills"],
        number_of_questions=state.get("number_of_questions", 5),
    )

    return {
        "interview_questions": result.questions,
    }


# --------------------------------------------------
# 5. Build the LangGraph workflow
# --------------------------------------------------

def build_resume_agent():

    workflow = StateGraph(ResumeAgentState)

    # Register nodes
    workflow.add_node("extract_skills", extract_skills_node)
    workflow.add_node("score_gap", score_gap_node)
    workflow.add_node("generate_questions", generate_questions_node)

    # Define sequential execution
    workflow.add_edge(START, "extract_skills")
    workflow.add_edge("extract_skills", "score_gap")
    workflow.add_edge("score_gap", "generate_questions")
    workflow.add_edge("generate_questions", END)

    # Compile the graph
    return workflow.compile()


# --------------------------------------------------
# 6. Function to run the complete agent
# --------------------------------------------------

def run_resume_agent(
    resume_path: str | Path,
    jd_path: str | Path,
    job_title: str,
    number_of_questions: int = 5,
) -> dict:

    agent = build_resume_agent()

    initial_state: ResumeAgentState = {
        "resume_path": str(resume_path),
        "jd_path": str(jd_path),
        "job_title": job_title,
        "number_of_questions": number_of_questions,
    }

    result = agent.invoke(
        initial_state,
        config={"recursion_limit": 6},
    )

    return result

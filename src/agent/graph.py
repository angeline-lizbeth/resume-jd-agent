
from pathlib import Path
from typing import TypedDict
from uuid import uuid4

from langgraph.graph import StateGraph, START, END

from src.document_parser import extract_text
from src.skill_extractor import (
    extract_resume_skills,
    extract_jd_skills,
)
from src.skill_matcher import calculate_skill_gap
from src.question_generator import generate_interview_questions

from src.observability import (
    create_langfuse_handler,
    trace_run,
    start_stage,
)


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

    resume_text = extract_text(state["resume_path"])
    jd_text = extract_text(state["jd_path"])

    with start_stage(
        "extract_skills",
        {
            "resume_character_count": len(resume_text),
            "jd_character_count": len(jd_text),
        },
    ) as span:

        resume_result = extract_resume_skills(resume_text)
        jd_result = extract_jd_skills(jd_text)

        result = {
            "resume_skills": resume_result.skills,
            "required_skills": jd_result.required_skills,
            "preferred_skills": jd_result.preferred_skills,
        }

        span.update(output=result)

    return result


# --------------------------------------------------
# 3. Node 2: Calculate skill gap
# --------------------------------------------------

def score_gap_node(state: ResumeAgentState) -> dict:

    with start_stage(
        "score_gap",
        {
            "resume_skills": state["resume_skills"],
            "required_skills": state["required_skills"],
            "preferred_skills": state["preferred_skills"],
        },
    ) as span:

        result = calculate_skill_gap(
            resume_skills=state["resume_skills"],
            required_skills=state["required_skills"],
            preferred_skills=state["preferred_skills"],
        )

        span.update(output=result)

    return result


# --------------------------------------------------
# 4. Node 3: Generate interview questions
# --------------------------------------------------

def generate_questions_node(state: ResumeAgentState) -> dict:

    with start_stage(
        "generate_questions",
        {
            "job_title": state["job_title"],
            "matched_skills": state["matched_skills"],
            "missing_skills": state["missing_skills"],
            "requested_question_count": state.get(
                "number_of_questions", 5
            ),
        },
    ) as span:

        result = generate_interview_questions(
            job_title=state["job_title"],
            matched_skills=state["matched_skills"],
            missing_skills=state["missing_skills"],
            number_of_questions=state.get(
                "number_of_questions", 5
            ),
        )

        output = {
            "interview_questions": result.questions,
        }

        span.update(
            output={
                "generated_question_count": len(result.questions)
            }
        )

    return output


# --------------------------------------------------
# 5. Build the LangGraph workflow
# --------------------------------------------------

def build_resume_agent():

    workflow = StateGraph(ResumeAgentState)

    workflow.add_node("extract_skills", extract_skills_node)
    workflow.add_node("score_gap", score_gap_node)
    workflow.add_node("generate_questions", generate_questions_node)

    workflow.add_edge(START, "extract_skills")
    workflow.add_edge("extract_skills", "score_gap")
    workflow.add_edge("score_gap", "generate_questions")
    workflow.add_edge("generate_questions", END)

    return workflow.compile()


# --------------------------------------------------
# 6. Run the complete agent with Langfuse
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

    # Generate a unique session ID for this run.
    session_id = str(uuid4())

    # Create the Langfuse callback handler.
    langfuse_handler = create_langfuse_handler()

    # Attach trace attributes and invoke the graph.
    with trace_run(session_id, job_title):

        result = agent.invoke(
            initial_state,
            config={
                "recursion_limit": 6,
                "callbacks": [langfuse_handler],
            },
        )

    print(f"Langfuse session ID: {session_id}")

    return result

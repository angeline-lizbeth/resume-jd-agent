
import asyncio
import json
from collections.abc import Mapping
from pathlib import Path
from typing import TypedDict
from uuid import uuid4

from langgraph.graph import StateGraph, START, END

from src.document_parser import extract_text
from src.skill_extractor import (
    extract_resume_skills,
    extract_jd_skills,
)
from src.question_generator import generate_interview_questions
from src.semantic_matcher import compare_skill_semantics
from src.agent.mcp_client import get_custom_mcp_tools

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

    semantic_matches: list[dict]

    interview_questions: list
    prep_sheet_path: str


# --------------------------------------------------
# 2. Helper: Normalize MCP tool responses
# --------------------------------------------------

def normalize_mcp_result(value) -> dict:
    """
    Convert MCP tool responses into a Python dictionary.

    MCP responses can arrive as dictionaries or as lists
    containing text blocks with JSON data.
    """

    if isinstance(value, Mapping):
        # Some MCP responses wrap content inside a dictionary.
        if "content" in value:
            return normalize_mcp_result(value["content"])

        return dict(value)

    if isinstance(value, list):

        for item in value:

            if isinstance(item, Mapping):

                if "text" in item:
                    return normalize_mcp_result(item["text"])

                if "content" in item:
                    return normalize_mcp_result(item["content"])

                # Direct dictionary inside the list.
                return dict(item)

            if isinstance(item, str):
                try:
                    return normalize_mcp_result(item)
                except (ValueError, TypeError, json.JSONDecodeError):
                    continue

        raise TypeError(
            "MCP returned a list, but no dictionary or valid JSON "
            "skill analysis could be extracted."
        )

    if isinstance(value, str):

        try:
            parsed = json.loads(value)
        except json.JSONDecodeError as exc:
            raise TypeError(
                f"MCP returned text instead of valid JSON: {value}"
            ) from exc

        return normalize_mcp_result(parsed)

    raise TypeError(
        f"Unexpected MCP response type: {type(value).__name__}"
    )


def normalize_mcp_save_result(value) -> str:
    """
    Convert the save_prep_sheet MCP response into readable text.
    """

    if isinstance(value, str):
        return value

    if isinstance(value, Mapping):

        if "content" in value:
            return normalize_mcp_save_result(value["content"])

        if "text" in value:
            return str(value["text"])

        return json.dumps(dict(value), ensure_ascii=False)

    if isinstance(value, list):

        text_parts = []

        for item in value:

            if isinstance(item, Mapping) and "text" in item:
                text_parts.append(str(item["text"]))

            elif isinstance(item, str):
                text_parts.append(item)

        if text_parts:
            return "\n".join(text_parts)

    return str(value)


# --------------------------------------------------
# 3. Node 1: Extract skills
# --------------------------------------------------

async def extract_skills_node(
    state: ResumeAgentState,
) -> dict:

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
# 4. Node 2: Calculate skill gap and semantic similarity
# --------------------------------------------------

async def score_gap_node(
    state: ResumeAgentState,
) -> dict:

    with start_stage(
        "score_gap",
        {
            "resume_skills": state["resume_skills"],
            "required_skills": state["required_skills"],
            "preferred_skills": state["preferred_skills"],
        },
    ) as span:

        # Discover the custom MCP tools.
        compute_tool, _ = await get_custom_mcp_tools()

        # Calculate exact skill matches using MCP.
        raw_result = await compute_tool.ainvoke(
            {
                "resume_skills": state["resume_skills"],
                "required_skills": state["required_skills"],
                "preferred_skills": state["preferred_skills"],
            }
        )

        # Normalize MCP response into a dictionary.
        skill_result = normalize_mcp_result(raw_result)

        # Verify that the expected analysis fields exist.
        required_fields = {
            "total_required_skills",
            "matched_skill_count",
            "matched_skills",
            "missing_skills",
            "match_percentage",
            "matched_preferred_skills",
            "missing_preferred_skills",
        }

        missing_fields = required_fields - skill_result.keys()

        if missing_fields:
            raise ValueError(
                f"MCP skill analysis is missing fields: "
                f"{sorted(missing_fields)}"
            )

        # Calculate semantic similarity using local Ollama embeddings.
        semantic_matches = compare_skill_semantics(
            resume_skills=state["resume_skills"],
            job_skills=state["required_skills"],
        )

        # Combine deterministic and semantic results.
        output = {
            **skill_result,
            "semantic_matches": semantic_matches,
        }

        span.update(output=output)

    return output


# --------------------------------------------------
# 5. Node 3: Generate questions and save using MCP
# --------------------------------------------------

async def generate_questions_node(
    state: ResumeAgentState,
) -> dict:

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

        # Generate interview questions.
        result = generate_interview_questions(
            job_title=state["job_title"],
            matched_skills=state["matched_skills"],
            missing_skills=state["missing_skills"],
            number_of_questions=state.get(
                "number_of_questions", 5
            ),
        )

        questions = result.questions

        # Convert Pydantic question objects into dictionaries.
        question_data = [
            question.model_dump()
            for question in questions
        ]

        # Prepare the complete skill analysis.
        analysis_result = {
            "total_required_skills": state["total_required_skills"],
            "matched_skill_count": state["matched_skill_count"],
            "matched_skills": state["matched_skills"],
            "missing_skills": state["missing_skills"],
            "match_percentage": state["match_percentage"],
            "matched_preferred_skills": state[
                "matched_preferred_skills"
            ],
            "missing_preferred_skills": state[
                "missing_preferred_skills"
            ],
            "semantic_matches": state.get(
                "semantic_matches", []
            ),
        }

        # Discover the save_prep_sheet MCP tool.
        _, save_tool = await get_custom_mcp_tools()

        # Use the resume filename as the candidate ID.
        candidate_id = Path(
            state["resume_path"]
        ).stem

        # Save analysis and interview questions through MCP.
        raw_save_result = await save_tool.ainvoke(
            {
                "candidate_id": candidate_id,
                "job_title": state["job_title"],
                "analysis_result": analysis_result,
                "interview_questions": question_data,
            }
        )

        save_result = normalize_mcp_save_result(raw_save_result)

        output = {
            "interview_questions": questions,
            "prep_sheet_path": save_result,
        }

        span.update(
            output={
                "generated_question_count": len(questions),
                "prep_sheet_saved": save_result,
                "semantic_match_count": len(
                    state.get("semantic_matches", [])
                ),
            }
        )

    return output


# --------------------------------------------------
# 6. Build the LangGraph workflow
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
# 7. Run the complete agent with Langfuse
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

    # Generate a unique session ID.
    session_id = str(uuid4())

    # Create Langfuse callback handler.
    langfuse_handler = create_langfuse_handler()

    # Attach trace attributes and execute the async graph.
    with trace_run(session_id, job_title):

        result = asyncio.run(
            agent.ainvoke(
                initial_state,
                config={
                    "recursion_limit": 6,
                    "callbacks": [langfuse_handler],
                },
            )
        )

    print(f"Langfuse session ID: {session_id}")

    return result


import json
import re
import urllib.request
import urllib.error

from dotenv import load_dotenv
from langfuse import get_client

from src.schemas import InterviewPrep


# Load environment variables
load_dotenv()

# Ollama configuration
OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "qwen3:4b"


def generate_interview_questions(
    job_title: str,
    matched_skills: list[str],
    missing_skills: list[str],
    number_of_questions: int = 5,
) -> InterviewPrep:

    """
    Generate targeted interview questions using Qwen3
    through Ollama, with Langfuse generation tracking.
    """

    # 1. Validate inputs
    if not job_title.strip():
        raise ValueError("Job title cannot be empty.")

    if number_of_questions < 1 or number_of_questions > 10:
        raise ValueError(
            "Number of questions must be between 1 and 10."
        )

    if not matched_skills and not missing_skills:
        raise ValueError("At least one skill must be provided.")

    # 2. Build a map of valid skill names
    all_skills = matched_skills + missing_skills

    skill_lookup = {
        re.sub(r"[^a-z0-9]", "", skill.lower()): skill
        for skill in all_skills
    }

    # 3. Prepare the prompt
    prompt = f"""
Generate exactly {number_of_questions} interview questions
for a {job_title} position.

Matched skills: {matched_skills}
Missing skills: {missing_skills}

Requirements:
- Focus mainly on missing skills.
- Use actual skill names from the supplied lists.
- Include matched skills when appropriate.
- Questions must suit fresh graduates with 0-2 years of experience.
- Include Technical, Practical and Scenario-based questions.
- Each question must be complete and meaningful.
- Include exactly 2 concise expected answer points.
- Give one short reason for each question.
- Keep each question and answer point concise.
- Never use placeholders or repeat questions.
- Do not explain your reasoning.

Return only valid JSON with this structure:

{{
  "questions": [
    {{
      "skill": "Django",
      "question": "What is Django and what are its main features?",
      "question_type": "Technical",
      "expected_answer_points": [
        "Django is a Python web framework.",
        "It follows the Model-Template-View architecture."
      ],
      "reason": "Django is required by the job description but missing from the resume."
    }}
  ]
}}

Replace the example with actual questions.
Return exactly {number_of_questions} questions.
"""

    # 4. Prepare the Ollama API request
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {
                "role": "user",
                "content": prompt,
            }
        ],
        "stream": False,
        "think": False,
        "format": "json",
        "options": {
            "temperature": 0.2,
            "num_ctx": 8192,
            "num_predict": 700,
        },
    }

    request_data = json.dumps(payload).encode("utf-8")

    request = urllib.request.Request(
        OLLAMA_URL,
        data=request_data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    # 5. Start Langfuse generation tracking
    client = get_client()

    with client.start_as_current_observation(
        name="qwen-interview-question-generation",
        as_type="generation",
        model=MODEL_NAME,
        input={
            "job_title": job_title,
            "matched_skills": matched_skills,
            "missing_skills": missing_skills,
            "requested_question_count": number_of_questions,
        },
        model_parameters={
            "temperature": 0.2,
            "num_ctx": 8192,
            "num_predict": 700,
        },
    ) as generation:

        try:
            # 6. Call Ollama
            with urllib.request.urlopen(
                request,
                timeout=600
            ) as response:
                api_response = json.loads(
                    response.read().decode("utf-8")
                )

            # 7. Capture actual Ollama token usage
            input_tokens = api_response.get(
                "prompt_eval_count", 0
            )

            output_tokens = api_response.get(
                "eval_count", 0
            )

            total_duration_ns = api_response.get(
                "total_duration", 0
            )

            # 8. Extract generated response
            response_text = (
                api_response.get("message", {})
                .get("content", "")
                .strip()
            )

            if not response_text:
                raise ValueError(
                    "Qwen returned an empty response. Check Ollama."
                )

            print("\n========== QWEN RESPONSE ==========")
            print(response_text)
            print("========== END RESPONSE ==========\n")

            # 9. Parse JSON
            try:
                data = json.loads(response_text)

            except json.JSONDecodeError as error:
                raise ValueError(
                    "Qwen returned invalid JSON."
                ) from error

            # 10. Validate using Pydantic
            result = InterviewPrep.model_validate(data)

            # 11. Validate question count
            if len(result.questions) != number_of_questions:
                raise ValueError(
                    f"Expected {number_of_questions} questions, "
                    f"but received {len(result.questions)}."
                )

            # 12. Correct and validate skill names
            for question in result.questions:

                normalized_skill = re.sub(
                    r"[^a-z0-9]",
                    "",
                    question.skill.lower()
                )

                if normalized_skill not in skill_lookup:
                    raise ValueError(
                        f"Unexpected skill generated: {question.skill}"
                    )

                question.skill = skill_lookup[normalized_skill]

            # 13. Reject placeholder content
            placeholders = {
                "missing",
                "skill1",
                "skill2",
                "skill3",
                "question",
                "point 1",
                "why this question is relevant",
            }

            for question in result.questions:

                if question.skill.strip().lower() in placeholders:
                    raise ValueError("Placeholder skill detected.")

                if (
                    "..." in question.question
                    or question.question.strip().lower().startswith("question")
                ):
                    raise ValueError("Placeholder question detected.")

                if not question.question.strip().endswith(("?", ".", "!")):
                    raise ValueError(
                        "Generated question appears incomplete."
                    )

                if len(question.expected_answer_points) != 2:
                    raise ValueError(
                        "Exactly two expected answer points are required."
                    )

                if any(
                    point.strip().lower().startswith("point ")
                    for point in question.expected_answer_points
                ):
                    raise ValueError(
                        "Placeholder answer points detected."
                    )

                if question.reason.strip().lower() in placeholders:
                    raise ValueError("Placeholder reason detected.")

            # 14. Update Langfuse BEFORE leaving the with block
            generation.update(
                output=result.model_dump(),
                usage_details={
                    "input": input_tokens,
                    "output": output_tokens,
                    "total": input_tokens + output_tokens,
                },
                metadata={
                    "total_duration_ms": round(
                        total_duration_ns / 1_000_000, 2
                    ),
                    "ollama_total_duration_ns": total_duration_ns,
                },
            )

        except urllib.error.URLError as error:

            generation.update(
                level="ERROR",
                status_message=str(error),
            )

            raise RuntimeError(
                f"Could not connect to Ollama: {error}"
            ) from error

        except Exception as error:

            generation.update(
                level="ERROR",
                status_message=str(error),
            )

            raise

    # 15. Return validated result
    return result

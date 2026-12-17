
from dotenv import load_dotenv
from langfuse import get_client, propagate_attributes
from langfuse.langchain import CallbackHandler


# Load credentials from the project-root .env file.
load_dotenv(override=False)


def create_langfuse_handler():
    """Create the Langfuse callback handler."""
    return CallbackHandler()


def trace_run(session_id: str, job_title: str):
    """Attach session information and metadata to a run."""
    return propagate_attributes(
        session_id=session_id,
        tags=["resume-jd-agent", "capstone"],
        metadata={
            "jobTitle": job_title,
            "project": "Resume-JD-Agent",
        },
        trace_name="Resume vs JD Analysis",
    )


def start_stage(name: str, input_data: dict):
    """Create a Langfuse span for an agent stage."""
    client = get_client()

    return client.start_as_current_observation(
        name=name,
        as_type="span",
        input=input_data,
    )


import json
import tempfile
import sys
from pathlib import Path
from uuid import uuid4

import streamlit as st
import pandas as pd

# Add the project root directory to Python's import path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.agent.graph import run_resume_agent


# --------------------------------------------------
# 1. Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Resume vs JD Agent",
    page_icon="📄",
    layout="wide",
)

st.title("📄 Resume vs Job Description Agent")

st.write(
    "Upload your resume and a job description to analyze "
    "your skill match and prepare for interviews."
)

st.divider()


# --------------------------------------------------
# 2. File upload section
# --------------------------------------------------

st.header("1. Upload Documents")

col1, col2 = st.columns(2)

with col1:
    resume_file = st.file_uploader(
        "Upload your Resume",
        type=["pdf", "docx", "txt"],
        key="resume_upload",
    )

with col2:
    jd_file = st.file_uploader(
        "Upload Job Description",
        type=["pdf", "docx", "txt"],
        key="jd_upload",
    )


# --------------------------------------------------
# 3. Job details
# --------------------------------------------------

st.header("2. Job Details")

job_title = st.text_input(
    "Job Title",
    placeholder="Example: Junior Python Developer",
)

number_of_questions = st.slider(
    "Number of Interview Questions",
    min_value=1,
    max_value=10,
    value=5,
)


# --------------------------------------------------
# 4. Run analysis
# --------------------------------------------------

analyze_button = st.button(
    "🚀 Analyze Resume",
    type="primary",
    use_container_width=True,
)

if analyze_button:

    if resume_file is None:
        st.error("Please upload your resume.")

    elif jd_file is None:
        st.error("Please upload the job description.")

    elif not job_title.strip():
        st.error("Please enter the job title.")

    else:

        try:
            # Store uploaded files temporarily.
            # They are deleted automatically after analysis.
            with tempfile.TemporaryDirectory() as temp_directory:

                temp_path = Path(temp_directory)

                unique_id = uuid4().hex[:8]

                resume_path = (
                    temp_path
                    / f"candidate_{unique_id}{Path(resume_file.name).suffix.lower()}"
                )

                jd_path = (
                    temp_path
                    / f"job_description_{unique_id}{Path(jd_file.name).suffix.lower()}"
                )

                resume_path.write_bytes(resume_file.getvalue())
                jd_path.write_bytes(jd_file.getvalue())

                # Run the complete LangGraph workflow.
                with st.spinner(
                    "Analyzing documents, comparing skills, "
                    "and generating interview questions... "
                    "This may take several minutes."
                ):

                    result = run_resume_agent(
                        resume_path=resume_path,
                        jd_path=jd_path,
                        job_title=job_title.strip(),
                        number_of_questions=number_of_questions,
                    )

            # Save the result in Streamlit session state.
            st.session_state["analysis_result"] = result
            st.session_state["analysis_job_title"] = job_title.strip()

            st.success("Resume analysis completed successfully!")

        except Exception as error:
            st.error(f"Analysis failed: {error}")
            st.exception(error)


# --------------------------------------------------
# 5. Display results
# --------------------------------------------------

if "analysis_result" in st.session_state:

    result = st.session_state["analysis_result"]

    st.divider()
    st.header("3. Resume Analysis Results")

    # ----------------------------------------------
    # Overall skill match
    # ----------------------------------------------

    match_percentage = result.get("match_percentage", 0)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Overall Skill Match",
            f"{match_percentage:.2f}%",
        )

    with col2:
        st.metric(
            "Matched Required Skills",
            f"{result.get('matched_skill_count', 0)} / "
            f"{result.get('total_required_skills', 0)}",
        )

    with col3:
        st.metric(
            "Missing Required Skills",
            len(result.get("missing_skills", [])),
        )

    st.progress(
        min(max(float(match_percentage) / 100, 0.0), 1.0)
    )

    # ----------------------------------------------
    # Matched and missing skills
    # ----------------------------------------------

    st.subheader("Skill Gap Analysis")

    matched_col, missing_col = st.columns(2)

    with matched_col:
        st.markdown("#### ✅ Matched Skills")

        matched_skills = result.get("matched_skills", [])

        if matched_skills:
            for skill in matched_skills:
                st.write(f"✓ {skill.title()}")
        else:
            st.info("No matching required skills found.")

    with missing_col:
        st.markdown("#### ❌ Missing Skills")

        missing_skills = result.get("missing_skills", [])

        if missing_skills:
            for skill in missing_skills:
                st.write(f"• {skill.title()}")
        else:
            st.success("All required skills are matched!")

    # ----------------------------------------------
    # Preferred skills
    # ----------------------------------------------

    st.subheader("Preferred Skills")

    preferred_col1, preferred_col2 = st.columns(2)

    with preferred_col1:
        st.markdown("**Matched Preferred Skills**")

        for skill in result.get("matched_preferred_skills", []):
            st.write(f"✓ {skill.title()}")

    with preferred_col2:
        st.markdown("**Missing Preferred Skills**")

        for skill in result.get("missing_preferred_skills", []):
            st.write(f"• {skill.title()}")

    # ----------------------------------------------
    # Semantic matching
    # ----------------------------------------------

    st.divider()
    st.header("4. Semantic Skill Comparison")

    st.write(
        "This section uses the local nomic-embed-text model "
        "to identify the closest related skill in your resume. "
        "Similarity does not prove skill proficiency."
    )

    semantic_matches = result.get("semantic_matches", [])

    if semantic_matches:

        semantic_df = pd.DataFrame(semantic_matches)

        semantic_df["requires_review"] = semantic_df[
            "requires_review"
        ].map({
            True: "Yes",
            False: "No",
        })

        semantic_df = semantic_df.rename(
            columns={
                "job_skill": "Job Skill",
                "closest_resume_skill": "Closest Resume Skill",
                "similarity_percent": "Similarity (%)",
                "requires_review": "Requires Review",
            }
        )

        st.dataframe(
            semantic_df,
            use_container_width=True,
            hide_index=True,
        )

    else:
        st.info("No semantic comparison results available.")

    # ----------------------------------------------
    # Interview preparation
    # ----------------------------------------------

    st.divider()
    st.header("5. Targeted Interview Questions")

    questions = result.get("interview_questions", [])

    if questions:

        for index, question in enumerate(questions, start=1):

            # Support Pydantic objects and dictionaries.
            if hasattr(question, "model_dump"):
                question = question.model_dump()

            with st.expander(
                f"Question {index}: {question['skill']}"
            ):

                st.markdown(
                    f"**Question:** {question['question']}"
                )

                st.write(
                    f"**Type:** {question['question_type']}"
                )

                st.markdown("**Expected Answer Points:**")

                for point in question["expected_answer_points"]:
                    st.write(f"• {point}")

                st.info(
                    f"Why this question? {question['reason']}"
                )

    else:
        st.info("No interview questions were generated.")

    # ----------------------------------------------
    # MCP saved preparation sheet
    # ----------------------------------------------

    st.divider()
    st.header("6. Download Interview Preparation Sheet")

    st.write(
        "The MCP save tool also stores the preparation sheet "
        "inside your project's data/processed/prep_sheets folder."
    )

    question_data = [
        question.model_dump()
        if hasattr(question, "model_dump")
        else question
        for question in questions
    ]

    prep_sheet = {
        "job_title": st.session_state["analysis_job_title"],
        "resume_skills": result.get("resume_skills", []),
        "required_skills": result.get("required_skills", []),
        "preferred_skills": result.get("preferred_skills", []),
        "skill_analysis": {
            "total_required_skills": result.get(
                "total_required_skills", 0
            ),
            "matched_skill_count": result.get(
                "matched_skill_count", 0
            ),
            "matched_skills": result.get("matched_skills", []),
            "missing_skills": result.get("missing_skills", []),
            "match_percentage": result.get("match_percentage", 0),
            "matched_preferred_skills": result.get(
                "matched_preferred_skills", []
            ),
            "missing_preferred_skills": result.get(
                "missing_preferred_skills", []
            ),
        },
        "semantic_matches": result.get("semantic_matches", []),
        "interview_questions": question_data,
    }

    json_data = json.dumps(
        prep_sheet,
        indent=4,
        ensure_ascii=False,
    )

    st.download_button(
        label="⬇️ Download Preparation Sheet (JSON)",
        data=json_data,
        file_name="resume_interview_preparation.json",
        mime="application/json",
        use_container_width=True,
    )

    st.success("Your analysis and preparation sheet are ready!")

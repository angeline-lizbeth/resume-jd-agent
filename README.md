# Resume vs JD Skill Gap & Interview Prep Agent

An AI-powered agent that analyses a candidate's resume against a job description, identifies skill gaps, calculates job compatibility, and generates targeted interview preparation questions.

## 1. Problem Statement

Job seekers often find it difficult to identify which skills from a job description are missing from their resumes and how to prepare for interviews effectively.

This project automates resume and job description analysis using locally running language models and an agent-based workflow. It provides deterministic skill matching, semantic skill comparisons, and personalized interview preparation.

## 2. Key Features

- Upload resumes and job descriptions in PDF, DOCX, and TXT formats.
- Extract skills using a locally running Qwen3:4b model.
- Calculate deterministic skill coverage.
- Identify missing and matched required skills.
- Compare semantically related skills using Nomic embeddings.
- Generate targeted interview questions based on skill gaps.
- Orchestrate the workflow using LangGraph.
- Integrate custom and official MCP tools.
- Save interview preparation results as JSON.
- Monitor workflow execution using Langfuse.
- Validate structured outputs using Pydantic.
- Evaluate deterministic skill-matching accuracy using test datasets.

## 3. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python 3.11 |
| User interface | Streamlit |
| Local LLM | Ollama – Qwen3:4b |
| Embedding model | Nomic Embed Text |
| LLM framework | LangChain |
| Agent orchestration | LangGraph |
| Tool integration | Model Context Protocol (MCP) |
| Structured validation | Pydantic |
| Observability | Langfuse |
| Document processing | PyPDF, python-docx |
| Testing | Python unittest |

## 4. Agent Workflow

The project follows a sequential Plan-and-Execute workflow with three main stages.

1. **Extract Skills**
   - Read the uploaded resume and job description.
   - Extract resume skills.
   - Identify required and preferred job skills using Qwen3:4b.

2. **Score Skill Gap**
   - Calculate deterministic skill overlap.
   - Identify matched and missing required skills.
   - Compare potentially related skills using Nomic embeddings.
   - Use MCP tools to perform skill calculations.

3. **Generate Interview Questions**
   - Generate targeted questions based on missing skills.
   - Validate the generated questions using Pydantic.
   - Save the preparation sheet through the custom MCP server.

## 5. Architecture

```text
                 User
                   |
                   v
             Streamlit UI
                   |
                   v
           Resume and JD Parser
                   |
                   v
              LangGraph
                   |
          +--------+--------+
          |        |        |
          v        v        v
       Extract   Score    Generate
       Skills    Gap      Questions
          |        |        |
          +--------+--------+
                   |
                   v
               MCP Tools
                   |
          +--------+--------+
          |                 |
          v                 v
    Skill Calculation   Save Prep Sheet
                   |
                   v
              Langfuse
          Tracing and Monitoring
```

## 6. Project Structure

```text
angeline-agent-capstone/
|
|-- data/
|   |-- samples/
|   |   |-- resumes/
|   |   |-- job_descriptions/
|   |-- external/
|   |-- processed/
|
|-- docs/
|   |-- architecture.md
|   |-- evaluation.md
|   |-- langfuse_traces/
|
|-- eval/
|   |-- dataset/
|   |-- run_eval.py
|   |-- failure_case.md
|
|-- src/
|   |-- agent/
|   |   |-- graph.py
|   |   |-- mcp_client.py
|   |   |-- mcp_server.py
|   |
|   |-- app.py
|   |-- config.py
|   |-- document_parser.py
|   |-- skill_extractor.py
|   |-- skill_matcher.py
|   |-- semantic_matcher.py
|   |-- question_generator.py
|   |-- pipeline.py
|   |-- schemas.py
|   |-- observability.py
|
|-- tests/
|-- .env.example
|-- .gitignore
|-- requirements.txt
|-- README.md
```

## 7. Prerequisites

Install the following before running the project:

- Python 3.11
- Ollama
- Node.js and npm (for the official Filesystem MCP server)
- A Langfuse Cloud account or compatible Langfuse deployment

### Download the required Ollama models

Open PowerShell and run:

```powershell
ollama pull qwen3:4b
ollama pull nomic-embed-text
```

Make sure Ollama is running before starting the application.

## 8. Installation and Setup

Clone the repository:

```powershell
git clone https://github.com/angeline-lizbeth/resume-jd-agent.git
cd angeline-agent-capstone
```

Create and activate a virtual environment:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Create a `.env` file in the project root using `.env.example` as a reference.

Add your Langfuse credentials:

```text
LANGFUSE_PUBLIC_KEY=your-public-key
LANGFUSE_SECRET_KEY=your-secret-key
LANGFUSE_BASE_URL=https://cloud.langfuse.com
```

Do not commit your actual `.env` file or credentials to GitHub.

## 9. Run the Application

From the project root, with the virtual environment activated:

```powershell
python -m streamlit run src/app.py
```

Open the local URL displayed in the terminal.

Upload a resume and job description, enter the job title, select the number of interview questions, and click **Analyze**.

The application displays the skill match percentage, matched skills, missing skills, semantic comparisons, and generated interview questions.

## 10. Testing and Evaluation

Run the complete unit test suite:

```powershell
python -m unittest discover -s tests -v
```

Run the evaluation dataset:

```powershell
python eval/run_eval.py
```

The evaluation covers:

- Deterministic skill overlap.
- Expected versus actual match percentage.
- Pydantic structured output validation.

### Verified Results

- 30 unit tests passed.
- 3 deterministic evaluation cases passed.
- 1 structured output validation check passed.
- Total: 4 evaluation checks passed.

Example deterministic evaluation cases:

| Test case | Expected match |
|---|---:|
| JD 001 | 55.56% |
| JD 002 | 100% |
| JD 003 | 0% |

## 11. MCP Integration

The project integrates two MCP servers:

**Custom Python FastMCP server**
- `compute_skill_overlap`: Calculates deterministic skill overlap.
- `save_prep_sheet`: Saves generated interview preparation results as JSON.

**Official Filesystem MCP server**
- `read_file`: Reads permitted files.
- `list_directory`: Lists files in permitted directories.

The agent uses these tools as part of its workflow.

## 12. Langfuse Observability

Langfuse is integrated to monitor the agent workflow.

It captures:
- Overall workflow traces.
- Individual stage spans.
- Skill extraction, skill scoring, and question generation.
- Interview question generation inputs and outputs.
- Execution and model usage information where available.

Screenshots of the Langfuse traces are available in:

```text
docs/langfuse_traces/
```

## 13. Limitations and Future Improvements

- Add OCR support for scanned PDF documents.
- Improve semantic matching with richer skill descriptions.
- Add downloadable PDF preparation reports.
- Improve inference speed on CPU-only systems.
- Expand evaluation datasets with more real-world resumes and job descriptions.

## 14. Demo

**Project demonstration video:** Add the recorded demo link here.

The demonstration should cover resume upload, job description analysis, skill gap calculation, interview question generation, MCP integration, and Langfuse tracing.


# System Architecture

## Overview

The Resume vs JD Skill Gap & Interview Prep Agent uses a sequential LangGraph workflow to analyse resumes against job descriptions.

## Main Components

1. **Streamlit UI:** Accepts resume and job description uploads.
2. **Document Parser:** Extracts text from PDF, DOCX and TXT files.
3. **Skill Extractor:** Uses Qwen3:4b to identify candidate and job-required skills.
4. **Skill Gap Analyzer:** Calculates deterministic skill overlap using custom MCP tools.
5. **Semantic Matcher:** Uses Nomic embeddings to identify potentially related skills.
6. **Interview Question Generator:** Generates targeted questions based on missing skills.
7. **MCP Server:** Provides skill overlap calculation and preparation sheet storage.
8. **Langfuse:** Provides tracing and observability.

## LangGraph Workflow

The workflow contains three sequential nodes:

- extract_skills
- score_gap
- generate_questions

## Output

The application produces a skill match percentage, matched and missing skills, semantic comparison results and targeted interview questions. A preparation sheet is saved in JSON format.

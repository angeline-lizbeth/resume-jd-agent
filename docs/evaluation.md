# Evaluation and Testing

## 1. Objective

The evaluation process checks whether the Resume vs JD Skill Gap & Interview Prep Agent produces reliable and consistent results.

The project uses deterministic evaluation, Pydantic validation and automated unit tests.

## 2. Evaluation Dataset

Three test cases are included in the evaluation dataset.

| Test Case | Description | Expected Match |
|---|---|---:|
| JD_001 | Sample resume with partial skill overlap | 55.56% |
| JD_002 | Resume containing all required JD skills | 100% |
| JD_003 | Resume with no matching required skills | 0% |

## 3. Evaluation Methods

### Deterministic Skill Matching

The system compares normalized resume skills against required job description skills.

The match percentage is calculated as:

Match Percentage = (Number of Matched Required Skills / Total Required Skills) × 100

Preferred skills are evaluated separately and are not included in the required-skill match percentage.

### Pydantic Structured Output Validation

Pydantic schemas validate structured outputs, including extracted skills and generated interview questions.

This helps ensure that the agent returns data in the expected format.

### Automated Unit Testing

Unit tests cover:

- PDF, DOCX and TXT document extraction.
- Skill normalization and deterministic matching.
- Semantic similarity calculations.
- Interview question generation.
- LangGraph workflow execution.
- MCP-related workflow integration.

## 4. Failure Case and Improvement

An identified issue involved equivalent skill names such as "RESTful API" and "REST API" being treated as different skills.

The skill normalization logic was improved by introducing aliases for equivalent terms.

This allows the deterministic matcher to recognize supported variations consistently.

## 5. Evaluation Results

The evaluation runner previously completed successfully with all four evaluation checks passing.

The three deterministic score cases and structured-output validation passed.

The complete automated test suite also previously passed 30 tests.

## 6. Limitations

- Semantic similarity is a supporting signal and does not prove that a candidate possesses a skill.
- The semantic review threshold is heuristic and may require tuning.
- Scanned PDFs without selectable text are not currently supported through OCR.
- LLM-generated skill extraction and interview questions may vary between runs.

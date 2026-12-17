# Failure Case: Skill Name Normalization

## 1. Problem

During initial testing, the skill matcher could incorrectly identify equivalent skills as different because of variations in their names.

For example:
- Resume: `RESTful API`
- Job description: `REST API`

Although both refer to the same skill, a direct string comparison may classify it as missing.

## 2. Root Cause

The initial comparison approach relied on exact string matching without accounting for common skill-name variations.

## 3. Fix Implemented

A skill normalization function was introduced in `src/skill_matcher.py`.

It standardizes skill names using:
- Lowercase conversion.
- Whitespace normalization.
- Skill aliases for equivalent terms.

For example:
- `RESTful API` → `rest api`
- `REST API` → `rest api`

## 4. Verification

The normalization logic was tested using automated unit tests.

The evaluation dataset also verifies that the calculated skill-match percentages exactly match the expected ground-truth values.

## 5. Outcome

Skill matching became more consistent and reliable when comparing different representations of equivalent technical skills.

All four current evaluation checks passed.


import math
from typing import Any

from langchain_ollama import OllamaEmbeddings


DEFAULT_EMBEDDING_MODEL = "nomic-embed-text"
DEFAULT_REVIEW_THRESHOLD = 0.65


def cosine_similarity(
    vector_a: list[float],
    vector_b: list[float]
) -> float:
    """Calculate cosine similarity between two embedding vectors."""

    if len(vector_a) != len(vector_b):
        raise ValueError(
            "Embedding vectors must have the same dimensions."
        )

    dot_product = sum(
        a * b for a, b in zip(vector_a, vector_b)
    )

    magnitude_a = math.sqrt(sum(a * a for a in vector_a))
    magnitude_b = math.sqrt(sum(b * b for b in vector_b))

    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0

    return dot_product / (magnitude_a * magnitude_b)


def compare_skill_semantics(
    resume_skills: list[str],
    job_skills: list[str],
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    review_threshold: float = DEFAULT_REVIEW_THRESHOLD,
) -> list[dict[str, Any]]:
    """
    Find the most semantically similar resume skill for each job skill.

    Semantic similarity is only a suggestion.
    Every result requires human review.

    The deterministic skill matcher remains responsible
    for deciding whether a skill is matched or missing.
    """

    clean_resume_skills = [
        skill.strip()
        for skill in resume_skills
        if skill.strip()
    ]

    clean_job_skills = [
        skill.strip()
        for skill in job_skills
        if skill.strip()
    ]

    if not clean_job_skills:
        return []

    if not clean_resume_skills:
        return [
            {
                "job_skill": skill,
                "closest_resume_skill": None,
                "similarity_percent": 0.0,
                "similarity_category": "No resume skills available",
                "requires_review": True,
            }
            for skill in clean_job_skills
        ]

    embeddings = OllamaEmbeddings(model=model_name)

    all_skills = clean_resume_skills + clean_job_skills

    vectors = embeddings.embed_documents(all_skills)

    resume_vectors = vectors[:len(clean_resume_skills)]
    job_vectors = vectors[len(clean_resume_skills):]

    results = []

    for job_skill, job_vector in zip(
        clean_job_skills,
        job_vectors
    ):

        similarities = [
            cosine_similarity(job_vector, resume_vector)
            for resume_vector in resume_vectors
        ]

        best_index = max(
            range(len(similarities)),
            key=lambda index: similarities[index],
        )

        best_similarity = max(
            0.0,
            similarities[best_index]
        )

        similarity_percent = round(
            best_similarity * 100,
            2
        )

        if best_similarity >= review_threshold:
            category = "Potential relationship - verify"
        else:
            category = "No strong relationship found"

        results.append({
            "job_skill": job_skill,
            "closest_resume_skill": clean_resume_skills[best_index],
            "similarity_percent": similarity_percent,
            "similarity_category": category,
            "requires_review": True,
        })

    return results

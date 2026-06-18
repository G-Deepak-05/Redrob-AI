"""
skill_scorer.py — Skill match scoring with anti-keyword-stuffing guard.

Scoring hierarchy:
  1. Exact skill name match in candidate.skills         → base 1.0
  2. Semantic synonym match                              → base 0.6–0.8
  3. Skill mentioned in career_history descriptions      → base 0.4
  4. No match                                            → 0.0

Each matched skill gets a proficiency trust multiplier,
an endorsement bonus, a duration bonus, and an assessment multiplier.

Anti-stuffing guard: if skill is "expert" but zero endorsements, < 6 months
use, no assessment, not in career descriptions → multiply by 0.5.
"""

import re
from typing import Optional


# ---------------------------------------------------------------------------
# Domain synonym / related-skill map for ML/AI/Retrieval roles
# ---------------------------------------------------------------------------
# Maps canonical skill names to synonyms/related terms with closeness scores
SKILL_SYNONYMS: dict[str, list[tuple[str, float]]] = {
    # Embeddings & Retrieval
    "embeddings": [
        ("sentence-transformers", 0.9), ("sentence transformers", 0.9),
        ("openai embeddings", 0.85), ("text embeddings", 0.85),
        ("vector embeddings", 0.85), ("embedding models", 0.85),
        ("bge", 0.8), ("e5", 0.8), ("dense retrieval", 0.8),
        ("semantic search", 0.75), ("bi-encoder", 0.75),
    ],
    "vector databases": [
        ("pinecone", 0.9), ("weaviate", 0.9), ("qdrant", 0.9),
        ("milvus", 0.9), ("faiss", 0.85), ("opensearch", 0.8),
        ("elasticsearch", 0.75), ("pgvector", 0.75), ("chroma", 0.8),
        ("annoy", 0.7), ("hnsw", 0.7), ("vector search", 0.8),
        ("vector store", 0.8), ("approximate nearest neighbor", 0.75),
        ("ann", 0.7),
    ],
    "hybrid search": [
        ("bm25", 0.85), ("elasticsearch", 0.8), ("opensearch", 0.8),
        ("lexical search", 0.75), ("sparse retrieval", 0.75),
        ("reciprocal rank fusion", 0.75), ("rrf", 0.75),
        ("keyword search", 0.65), ("full-text search", 0.65),
    ],
    "ranking systems": [
        ("information retrieval", 0.85), ("ir systems", 0.85),
        ("search ranking", 0.9), ("recommendation systems", 0.75),
        ("recommender systems", 0.75), ("reranking", 0.9), ("re-ranking", 0.9),
        ("learning to rank", 0.9), ("ltr", 0.9), ("listwise ranking", 0.85),
        ("pointwise ranking", 0.85), ("pairwise ranking", 0.85),
    ],
    "evaluation frameworks": [
        ("ndcg", 0.9), ("mrr", 0.9), ("map", 0.85), ("precision at k", 0.85),
        ("recall at k", 0.85), ("a/b testing", 0.8), ("online evaluation", 0.8),
        ("offline evaluation", 0.8), ("benchmark", 0.7), ("ragas", 0.75),
    ],
    "python": [
        ("pyspark", 0.7), ("numpy", 0.65), ("pandas", 0.65),
        ("pytorch", 0.7), ("tensorflow", 0.65), ("scikit-learn", 0.65),
        ("sklearn", 0.65), ("fastapi", 0.6), ("flask", 0.6),
    ],
    "llm fine-tuning": [
        ("lora", 0.9), ("qlora", 0.9), ("peft", 0.85), ("rlhf", 0.8),
        ("instruction tuning", 0.85), ("sft", 0.8), ("supervised fine-tuning", 0.85),
        ("dpo", 0.8), ("fine tuning", 0.9), ("finetuning", 0.9),
        ("model fine-tuning", 0.9),
    ],
    "learning-to-rank": [
        ("ltr", 0.95), ("ranknet", 0.9), ("lambdamart", 0.9),
        ("xgboost ranking", 0.85), ("lightgbm ranking", 0.85),
        ("gradient boosting", 0.6), ("catboost", 0.6),
    ],
    "elasticsearch": [
        ("opensearch", 0.85), ("solr", 0.7), ("lucene", 0.75),
        ("elastic", 0.95), ("es", 0.8),
    ],
    "distributed systems": [
        ("kafka", 0.7), ("spark", 0.7), ("hadoop", 0.65),
        ("kubernetes", 0.6), ("microservices", 0.6), ("ray", 0.7),
        ("dask", 0.65), ("celery", 0.6),
    ],
    "nlp": [
        ("natural language processing", 0.98), ("text processing", 0.8),
        ("text classification", 0.75), ("named entity recognition", 0.75),
        ("ner", 0.75), ("transformers", 0.85), ("bert", 0.85),
        ("gpt", 0.8), ("llm", 0.8), ("large language models", 0.8),
        ("language models", 0.8),
    ],
    "machine learning": [
        ("ml", 0.95), ("deep learning", 0.85), ("neural networks", 0.8),
        ("statistical learning", 0.75), ("supervised learning", 0.75),
        ("unsupervised learning", 0.7), ("reinforcement learning", 0.65),
    ],
}

# Proficiency trust multipliers
PROFICIENCY_MULTIPLIER = {
    "expert": 1.0,
    "advanced": 0.85,
    "intermediate": 0.65,
    "beginner": 0.40,
}

# Consulting firm names that JD explicitly penalizes
CONSULTING_FIRMS = {
    "tcs", "tata consultancy services", "infosys", "wipro",
    "accenture", "cognizant", "capgemini", "hcl", "tech mahindra",
    "mphasis", "hexaware", "ltimindtree", "mindtree", "lt infotech",
}


def _normalize(text: str) -> str:
    """Lowercase and strip for comparison."""
    return text.lower().strip()


def _skill_in_career(skill_name: str, career_history: list) -> bool:
    """Check if skill name (or close variant) appears in any career description."""
    needle = _normalize(skill_name)
    # Also check synonyms
    synonyms = [s[0] for s in SKILL_SYNONYMS.get(needle, [])]
    all_terms = [needle] + synonyms

    for job in career_history:
        desc = _normalize(job.get("description", ""))
        for term in all_terms:
            if term in desc:
                return True
    return False


def _find_skill_match(
    skill_name: str,
    candidate_skills: list,
    career_history: list,
) -> tuple[float, Optional[dict]]:
    """
    Returns (base_score, matched_skill_dict | None).
    base_score: 1.0 (exact), 0.6-0.9 (synonym), 0.4 (career mention), 0.0 (no match)
    """
    needle = _normalize(skill_name)

    # 1. Exact match
    for skill in candidate_skills:
        if _normalize(skill["name"]) == needle:
            return 1.0, skill

    # 2. Synonym / semantic match
    synonyms = SKILL_SYNONYMS.get(needle, [])
    for synonym, closeness in synonyms:
        for skill in candidate_skills:
            if _normalize(skill["name"]) == _normalize(synonym):
                return closeness, skill

    # Also check if any candidate skill is a synonym of the JD skill
    for skill in candidate_skills:
        cname = _normalize(skill["name"])
        # Check if this candidate skill is in any synonym list for the JD skill
        for syn, closeness in synonyms:
            if _normalize(syn) == cname:
                return closeness, skill
        # Partial substring match for multi-word skills
        if len(needle) > 4 and needle in cname:
            return 0.65, skill
        if len(cname) > 4 and cname in needle:
            return 0.65, skill

    # 3. Career description mention
    if _skill_in_career(skill_name, career_history):
        return 0.4, None

    return 0.0, None


def _trust_multiplier(
    skill_dict: Optional[dict],
    skill_name: str,
    career_history: list,
    assessment_scores: dict,
) -> float:
    """Compute the trust multiplier for a matched skill."""
    if skill_dict is None:
        # Only a career description match — moderate trust
        return 0.55

    proficiency = skill_dict.get("proficiency", "intermediate")
    endorsements = skill_dict.get("endorsements", 0)
    duration_months = skill_dict.get("duration_months", 0)

    trust = PROFICIENCY_MULTIPLIER.get(proficiency, 0.65)

    # Endorsements bonus
    if endorsements > 20:
        trust = min(1.0, trust * 1.1)

    # Duration bonus
    if duration_months > 24:
        trust = min(1.0, trust * 1.05)

    # Assessment score multiplier
    skill_lower = _normalize(skill_name)
    for assess_skill, assess_score in assessment_scores.items():
        if _normalize(assess_skill) == skill_lower or skill_lower in _normalize(assess_skill):
            trust *= assess_score / 100
            break

    # Anti-keyword-stuffing guard
    # If "expert" but zero endorsements, <6 months, no assessment, no career mention
    in_career = _skill_in_career(skill_name, career_history)
    has_assessment = any(
        skill_lower in _normalize(k) or _normalize(k) in skill_lower
        for k in assessment_scores
    )
    if (
        proficiency == "expert"
        and endorsements == 0
        and duration_months < 6
        and not has_assessment
        and not in_career
    ):
        trust *= 0.5

    return min(1.0, trust)


def skill_match_score(candidate: dict, jd: dict) -> float:
    """
    Compute the skill match score (0–1) for a candidate vs the JD.

    Required skills contribute full weight; preferred skills contribute 40% weight.
    """
    candidate_skills = candidate.get("skills", [])
    career_history = candidate.get("career_history", [])
    assessment_scores = (
        candidate.get("redrob_signals", {}).get("skill_assessment_scores", {}) or {}
    )

    required_skills = jd.get("required_skills", [])
    preferred_skills = jd.get("preferred_skills", [])

    if not required_skills and not preferred_skills:
        return 0.5  # No skills specified → neutral

    total_weight = 0.0
    total_score = 0.0

    # Score required skills
    for skill_name in required_skills:
        base_score, matched_skill = _find_skill_match(
            skill_name, candidate_skills, career_history
        )
        trust = _trust_multiplier(
            matched_skill, skill_name, career_history, assessment_scores
        )
        final = base_score * trust
        total_score += final * 1.0
        total_weight += 1.0

    # Score preferred skills (40% weight relative to required)
    for skill_name in preferred_skills:
        base_score, matched_skill = _find_skill_match(
            skill_name, candidate_skills, career_history
        )
        trust = _trust_multiplier(
            matched_skill, skill_name, career_history, assessment_scores
        )
        final = base_score * trust
        total_score += final * 0.4
        total_weight += 0.4

    if total_weight == 0:
        return 0.5

    return min(1.0, total_score / total_weight)


def count_matched_required_skills(candidate: dict, jd: dict) -> int:
    """Count how many required skills have any match (for reasoning string)."""
    candidate_skills = candidate.get("skills", [])
    career_history = candidate.get("career_history", [])
    required_skills = jd.get("required_skills", [])
    count = 0
    for skill_name in required_skills:
        base_score, _ = _find_skill_match(skill_name, candidate_skills, career_history)
        if base_score > 0:
            count += 1
    return count


def is_consulting_only_background(candidate: dict) -> bool:
    """Return True if candidate has ONLY consulting firm background."""
    career_history = candidate.get("career_history", [])
    if not career_history:
        return False
    for job in career_history:
        company = _normalize(job.get("company", ""))
        is_consulting = any(firm in company for firm in CONSULTING_FIRMS)
        if not is_consulting:
            return False
    return True

"""
education_scorer.py — Education fit scoring.

Score = (degree_match * 0.5) + (field_relevance * 0.3) + (tier_score * 0.2)

Takes the highest education entry (by degree rank).
"""

import re


DEGREE_RANK: dict[str, float] = {
    "phd": 5.0,
    "ph.d": 5.0,
    "ph.d.": 5.0,
    "doctorate": 5.0,
    "m.tech": 4.0,
    "mtech": 4.0,
    "m.s.": 4.0,
    "ms": 4.0,
    "m.e.": 4.0,
    "m.sc": 3.8,
    "m.sc.": 3.8,
    "msc": 3.8,
    "mba": 3.5,
    "pgdm": 3.2,
    "b.tech": 3.0,
    "btech": 3.0,
    "b.e.": 3.0,
    "be": 3.0,
    "b.sc": 2.5,
    "bsc": 2.5,
    "b.sc.": 2.5,
    "b.com": 2.0,
    "bca": 2.5,
    "mca": 3.5,
    "diploma": 2.0,
    "other": 1.0,
}

TIER_SCORE: dict[str, float] = {
    "tier_1": 1.0,
    "tier_2": 0.75,
    "tier_3": 0.55,
    "tier_4": 0.35,
    "unknown": 0.45,
}

# Keywords for field relevance (tech/AI/ML focused)
FIELD_KEYWORDS_HIGH = {
    "computer science", "cs", "artificial intelligence", "machine learning",
    "data science", "information technology", "it", "computer engineering",
    "information systems", "software engineering", "computing",
    "electronics and computer", "electronics & computer",
    "computer applications", "statistics", "mathematics", "applied mathematics",
}
FIELD_KEYWORDS_MED = {
    "electronics", "electrical engineering", "ee", "ece",
    "instrumentation", "telecommunication", "engineering", "physics",
    "operations research", "quantitative methods",
}


def _normalize(text: str) -> str:
    return text.lower().strip() if text else ""


def _degree_score(degree: str, jd_required_education: str) -> float:
    """
    Score how well the candidate's degree meets the JD requirement.

    Returns 0.0–1.0.
    """
    if not degree:
        return 0.4  # Unknown degree — neutral-low

    d = _normalize(degree)

    # Find degree rank
    cand_rank = 1.0
    for key, rank in DEGREE_RANK.items():
        if key in d or d in key:
            cand_rank = rank
            break

    # Required education rank (from JD string)
    req_d = _normalize(jd_required_education or "b.tech")
    req_rank = 3.0  # Default: B.Tech
    for key, rank in DEGREE_RANK.items():
        if key in req_d or req_d in key:
            req_rank = rank
            break

    if cand_rank >= req_rank:
        # Meets or exceeds requirement
        excess = cand_rank - req_rank
        return min(1.0, 0.75 + excess * 0.05)
    else:
        # Below requirement
        deficit = req_rank - cand_rank
        return max(0.2, 0.75 - deficit * 0.15)


def _field_relevance(field: str) -> float:
    """Score field of study relevance for a tech/AI role."""
    if not field:
        return 0.4
    f = _normalize(field)

    for keyword in FIELD_KEYWORDS_HIGH:
        if keyword in f:
            return 1.0

    for keyword in FIELD_KEYWORDS_MED:
        if keyword in f:
            return 0.6

    return 0.2


def _best_education_entry(education: list) -> dict | None:
    """Return the highest-ranked education entry."""
    if not education:
        return None

    def rank_edu(entry):
        degree = _normalize(entry.get("degree", ""))
        for key, rank in DEGREE_RANK.items():
            if key in degree or degree in key:
                return rank
        return 1.0

    return max(education, key=rank_edu)


def education_fit_score(candidate: dict, jd: dict) -> float:
    """
    Compute education fit score (0–1).

    Uses the best education entry (highest degree).
    Score = degree_match*0.5 + field_relevance*0.3 + tier_score*0.2
    """
    education = candidate.get("education", [])
    jd_required_education = jd.get("required_education", "B.Tech")

    if not education:
        return 0.30  # No education info — below neutral

    best = _best_education_entry(education)

    degree = best.get("degree", "")
    field = best.get("field_of_study", "")
    tier = best.get("tier", "unknown")

    d_score = _degree_score(degree, jd_required_education)
    f_score = _field_relevance(field)
    t_score = TIER_SCORE.get(tier, 0.45)

    final = d_score * 0.5 + f_score * 0.3 + t_score * 0.2

    return min(1.0, final)


def has_premium_education(candidate: dict) -> bool:
    """Returns True if candidate has any tier_1 or tier_2 education."""
    return any(
        e.get("tier") in ("tier_1", "tier_2")
        for e in candidate.get("education", [])
    )

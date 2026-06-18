"""
title_scorer.py — Title & career fit scoring.

Uses a dynamically-built TITLE_SIMILARITY_MAP (fetched via LLM once, cached)
to score candidate titles against the JD role.

Career trajectory:
  - Current title: full weight
  - Prior titles: decaying by 0.8x per step back
  - Trajectory bonus: +0.05 if candidate has been progressively moving
    toward more relevant/senior roles
"""

import json
import os
from pathlib import Path
from typing import Optional


# Fallback map for ML Engineer / Applied AI roles
DEFAULT_TITLE_MAP: dict[str, float] = {
    # Tier 1 — Direct matches
    "machine learning engineer": 1.0,
    "ml engineer": 1.0,
    "applied ml engineer": 1.0,
    "applied machine learning engineer": 1.0,
    "ai engineer": 0.95,
    "applied ai engineer": 0.95,
    "senior machine learning engineer": 1.0,
    "staff machine learning engineer": 1.0,
    "principal machine learning engineer": 1.0,
    # Tier 2 — Strong overlap
    "nlp engineer": 0.90,
    "search engineer": 0.90,
    "information retrieval engineer": 0.90,
    "ranking engineer": 0.95,
    "retrieval engineer": 0.95,
    "recommendation engineer": 0.88,
    "recommender systems engineer": 0.90,
    "research engineer": 0.85,
    # Tier 3 — Good overlap
    "data scientist": 0.80,
    "applied scientist": 0.82,
    "research scientist": 0.75,
    "ml scientist": 0.85,
    "ai scientist": 0.82,
    "senior data scientist": 0.80,
    "principal data scientist": 0.80,
    # Tier 4 — Partial overlap
    "data engineer": 0.50,
    "software engineer": 0.40,
    "backend engineer": 0.38,
    "platform engineer": 0.40,
    "infrastructure engineer": 0.35,
    "sde": 0.35,
    "full stack engineer": 0.30,
    "full-stack engineer": 0.30,
    # Tier 5 — Weak / adjacent
    "analytics engineer": 0.40,
    "ml ops engineer": 0.55,
    "mlops engineer": 0.55,
    "ml platform engineer": 0.60,
    "ai platform engineer": 0.60,
    # Low relevance
    "product manager": 0.10,
    "data analyst": 0.30,
    "devops engineer": 0.20,
    "product analyst": 0.15,
}

TITLE_MAP_CACHE = Path(__file__).parent.parent / "title_map.json"


def _get_title_map(jd: dict) -> dict[str, float]:
    """Load title similarity map, using cache or fallback."""
    if TITLE_MAP_CACHE.exists():
        with open(TITLE_MAP_CACHE, "r") as f:
            return json.load(f)

    # Try to build dynamically with LLM
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if api_key:
        try:
            return _build_title_map_with_llm(jd)
        except Exception as e:
            print(f"[Title Scorer] LLM title map failed ({e}), using default")

    return DEFAULT_TITLE_MAP


def _build_title_map_with_llm(jd: dict) -> dict[str, float]:
    """Ask LLM to produce a similarity map for the JD role."""
    import anthropic

    client = anthropic.Anthropic()
    role = jd.get("role_title", "ML Engineer")
    responsibilities = jd.get("key_responsibilities", [])
    resp_str = "\n".join(f"- {r}" for r in responsibilities[:5])

    prompt = f"""You are an expert technical recruiter. Given the following job role and responsibilities, 
produce a JSON dict mapping related job titles to a relevance score (0.0 to 1.0).

Include at least 40 titles spanning: exact matches (1.0), closely related (0.7-0.99), 
moderately related (0.4-0.69), and weakly related (0.1-0.39).

The role is: {role}
Key responsibilities:
{resp_str}

Return ONLY a valid JSON dict, no explanation:
{{"Machine Learning Engineer": 1.0, "Data Scientist": 0.8, ...}}
"""

    message = client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=1500,
        messages=[{"role": "user", "content": prompt}],
    )
    text = message.content[0].text.strip()
    if text.startswith("```"):
        lines = [l for l in text.split("\n") if not l.startswith("```")]
        text = "\n".join(lines)

    title_map = json.loads(text)
    # Normalize keys to lowercase
    normalized = {k.lower().strip(): float(v) for k, v in title_map.items()}

    # Cache it
    TITLE_MAP_CACHE.parent.mkdir(parents=True, exist_ok=True)
    with open(TITLE_MAP_CACHE, "w") as f:
        json.dump(normalized, f, indent=2)

    return normalized


def _score_title(title: str, title_map: dict[str, float]) -> float:
    """Score a single job title against the map. Returns 0.0–1.0."""
    if not title:
        return 0.0
    t = title.lower().strip()

    # Exact lookup
    if t in title_map:
        return title_map[t]

    # Partial / substring match — require meaningful keyword overlap
    best = 0.0
    stop = {"engineer", "senior", "staff", "principal", "junior", "lead", "the", "and", "of", "at", "developer", "manager", "analyst"}
    t_words = set(t.split())
    t_core = t_words - stop

    for map_title, score in title_map.items():
        m_words = set(map_title.split())
        m_core = m_words - stop
        if t_core and m_core:
            overlap = len(t_core & m_core) / max(len(t_core), len(m_core))
            # Only give partial credit if there's meaningful overlap (>0)
            if overlap > 0:
                adjusted = score * overlap  # More conservative: just scale by overlap
                best = max(best, adjusted)

    # Cap partial match score at 0.6 to avoid inflating unrelated titles
    return min(best, 0.60)


def _career_trajectory_bonus(career_history: list, title_map: dict) -> float:
    """Return +0.05 if candidate shows a clear upward trajectory toward the target role."""
    if len(career_history) < 2:
        return 0.0

    # Sort by date
    sorted_jobs = sorted(
        career_history,
        key=lambda j: j.get("start_date", "1900-01-01"),
    )

    scores = [_score_title(j.get("title", ""), title_map) for j in sorted_jobs]

    # Check if trend is improving (more recent = higher score)
    if len(scores) >= 2 and scores[-1] >= scores[-2]:
        # Improving or stable — award small bonus
        if scores[-1] > scores[0]:
            return 0.05

    return 0.0


def title_career_fit_score(candidate: dict, jd: dict) -> float:
    """
    Score the candidate's title and career history fit.

    current_title → full weight
    prior roles → 0.8^n decay (most recent = 0.8, next = 0.64, etc.)
    career trajectory bonus → +0.05 if trending upward
    """
    title_map = _get_title_map(jd)
    profile = candidate.get("profile", {})
    career_history = candidate.get("career_history", [])

    # Score current title
    current_title = profile.get("current_title", "")
    current_score = _score_title(current_title, title_map)

    # Sort career history: most recent first (current = is_current, then by start_date)
    sorted_history = sorted(
        career_history,
        key=lambda j: (
            0 if j.get("is_current") else 1,
            -(len(j.get("start_date", "1900-01-01"))),
            j.get("start_date", "1900-01-01"),
        ),
        reverse=False,
    )
    # Actually sort descending by recency
    sorted_history = sorted(
        career_history,
        key=lambda j: j.get("start_date", "1900-01-01"),
        reverse=True,
    )

    # Current title already scored; score historical titles with decay
    total_score = current_score
    total_weight = 1.0

    decay = 0.8
    for i, job in enumerate(sorted_history[:5]):  # Max 5 history entries
        hist_title = job.get("title", "")
        h_score = _score_title(hist_title, title_map)
        weight = decay ** (i + 1)  # 0.8, 0.64, 0.512 ...
        total_score += h_score * weight
        total_weight += weight

    raw = total_score / total_weight if total_weight > 0 else 0.0

    # Trajectory bonus
    raw += _career_trajectory_bonus(career_history, title_map)

    return min(1.0, raw)

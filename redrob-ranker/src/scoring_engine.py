"""
scoring_engine.py — Main CandidateScoringEngine composing all sub-scorers.

Applies weights, global honeypot multipliers, and computes the final
normalized score in the 0.20–0.99 range.
"""

from .skill_scorer import skill_match_score, count_matched_required_skills, is_consulting_only_background
from .title_scorer import title_career_fit_score
from .experience_scorer import experience_fit_score
from .education_scorer import education_fit_score
from .behavioral_scorer import behavioral_signals_score, is_ghost_profile, is_honeypot_candidate
from .availability_scorer import availability_fit_score
from .utils import recency_score

# Scoring weights (must sum to 1.0)
WEIGHTS = {
    "skill_match":        0.28,
    "title_career_fit":   0.22,
    "experience_fit":     0.12,
    "education_fit":      0.08,
    "behavioral_signals": 0.18,
    "availability_fit":   0.07,
    "recency_activity":   0.05,
}

assert abs(sum(WEIGHTS.values()) - 1.0) < 1e-9, "Weights must sum to 1.0"


class CandidateScoringEngine:
    """
    Score a candidate against a parsed job description.

    Usage:
        engine = CandidateScoringEngine()
        score, reasoning = engine.score(candidate, jd)
    """

    def __init__(self):
        self.weights = WEIGHTS

    def score(self, candidate: dict, jd: dict) -> tuple[float, str]:
        """
        Score a candidate (0–1 raw, then normalized to 0.20–0.99).

        Returns:
            (final_score, reasoning_string)
        """
        final_score, component_scores = self._compute_scores(candidate, jd)
        reasoning = self._build_reasoning(candidate, jd, component_scores)
        return final_score, reasoning

    def _compute_scores(self, candidate: dict, jd: dict) -> tuple[float, dict]:
        """Compute all component scores and the weighted final score.
        
        Returns:
            (final_score: float, component_scores: dict)
        """
        signals = candidate.get("redrob_signals", {}) or {}

        component_scores = {
            "skill_match":        skill_match_score(candidate, jd),
            "title_career_fit":   title_career_fit_score(candidate, jd),
            "experience_fit":     experience_fit_score(candidate, jd),
            "education_fit":      education_fit_score(candidate, jd),
            "behavioral_signals": behavioral_signals_score(signals),
            "availability_fit":   availability_fit_score(signals, jd),
            "recency_activity":   recency_score(signals),
        }

        raw_score = sum(
            self.weights[k] * v for k, v in component_scores.items()
        )

        # ── Global Multipliers ───────────────────────────────────────────────

        # Honeypot: high completeness + extremely low engagement
        if is_honeypot_candidate(signals):
            raw_score *= 0.80

        # Ghost profile: high completeness + very old last activity
        if is_ghost_profile(signals):
            raw_score *= 0.85

        # Consulting-only background penalty (JD explicitly warns against this)
        if is_consulting_only_background(candidate) and jd.get("consulting_firms_penalize", False):
            raw_score *= 0.88

        # Experience sanity check: salary wildly mismatched to experience
        # (e.g. 0-1 yrs exp but expecting 50+ LPA → likely noise)
        years_exp = candidate.get("profile", {}).get("years_of_experience", 5) or 5
        cand_salary = signals.get("expected_salary_range_inr_lpa", {}) or {}
        cand_min_sal = float(cand_salary.get("min", 0) or 0)
        if years_exp < 2 and cand_min_sal > 40:
            raw_score *= 0.85  # Suspicious salary expectation
        elif years_exp > 15 and cand_min_sal < 5:
            raw_score *= 0.90  # Suspicious low expectation for senior

        # Clamp to [0, 1] before normalization
        raw_score = max(0.0, min(1.0, raw_score))

        # Normalize to 0.20–0.99 range
        final_score = 0.20 + (raw_score * 0.79)
        final_score = round(final_score, 4)

        return final_score, component_scores

    def _build_reasoning(self, candidate: dict, jd: dict, component_scores: dict) -> str:
        """Build a concise one-line reasoning string for the ranking output."""
        profile = candidate.get("profile", {}) or {}
        signals = candidate.get("redrob_signals", {}) or {}
        education = candidate.get("education", []) or []

        title = profile.get("current_title", "N/A")
        yoe = profile.get("years_of_experience", 0)
        rr = signals.get("recruiter_response_rate", 0) or 0

        # Count matched required skills
        matched_skills = count_matched_required_skills(candidate, jd)

        # Build highlight string for notable signals
        highlights = []

        gh = signals.get("github_activity_score", -1)
        if gh is not None and gh != -1 and float(gh) > 70:
            highlights.append(f"GitHub {gh:.0f}/100")

        rt = signals.get("avg_response_time_hours", 999) or 999
        if float(rt) < 12:
            highlights.append("responds in <12h")

        if any(e.get("tier") in ("tier_1",) for e in education):
            highlights.append("tier-1 grad")
        elif any(e.get("tier") in ("tier_2",) for e in education):
            highlights.append("tier-2 grad")

        assessment_scores = signals.get("skill_assessment_scores", {}) or {}
        if assessment_scores:
            avg_assessment = sum(assessment_scores.values()) / len(assessment_scores)
            if avg_assessment > 75:
                highlights.append(f"assess avg {avg_assessment:.0f}/100")

        np_days = signals.get("notice_period_days", 90) or 90
        if float(np_days) <= 15:
            highlights.append("immediate joiner")

        # Add top component score if notable
        top_component = max(component_scores, key=component_scores.get)
        if top_component == "skill_match" and component_scores["skill_match"] > 0.85:
            highlights.append(f"strong skill match")
        elif top_component == "title_career_fit" and component_scores["title_career_fit"] > 0.90:
            highlights.append(f"direct role match")

        highlight_str = "; " + ", ".join(highlights[:3]) if highlights else ""

        return (
            f"{title} with {yoe:.1f} yrs; "
            f"{matched_skills}/{len(jd.get('required_skills', []))} req skills; "
            f"response rate {rr:.2f}"
            f"{highlight_str}."
        )

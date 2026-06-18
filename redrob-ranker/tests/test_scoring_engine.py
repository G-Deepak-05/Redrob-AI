"""
test_scoring_engine.py — Unit tests for each individual scorer.

Run with: python -m pytest tests/ -v
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest


# ── Test Data ──────────────────────────────────────────────────────────────

SAMPLE_JD = {
    "role_title": "Machine Learning Engineer",
    "required_skills": [
        "embeddings", "vector databases", "Python", "ranking systems", "evaluation frameworks"
    ],
    "preferred_skills": [
        "llm fine-tuning", "learning-to-rank", "distributed systems"
    ],
    "min_experience_years": 5,
    "preferred_experience_years": 9,
    "required_education": "B.Tech",
    "work_mode": "hybrid",
    "location": "Pune or Noida",
    "salary_budget_lpa": None,
    "consulting_firms_penalize": True,
}

IDEAL_CANDIDATE = {
    "candidate_id": "CAND_0000001",
    "profile": {
        "current_title": "Machine Learning Engineer",
        "years_of_experience": 7.0,
        "current_company": "Razorpay",
        "current_industry": "FinTech",
    },
    "career_history": [
        {
            "company": "Razorpay",
            "title": "Machine Learning Engineer",
            "start_date": "2022-01-01",
            "end_date": None,
            "duration_months": 30,
            "is_current": True,
            "industry": "FinTech",
            "company_size": "1001-5000",
            "description": "Built embeddings-based retrieval system using FAISS and sentence-transformers. Designed evaluation framework with NDCG and MRR metrics. Deployed ranking models to production at scale.",
        },
        {
            "company": "Flipkart",
            "title": "Data Scientist",
            "start_date": "2019-01-01",
            "end_date": "2022-01-01",
            "duration_months": 36,
            "is_current": False,
            "industry": "E-commerce",
            "company_size": "10001+",
            "description": "Built recommendation systems using vector databases. Worked on Python-based ML pipelines.",
        },
    ],
    "education": [
        {
            "institution": "IIT Bombay",
            "degree": "B.Tech",
            "field_of_study": "Computer Science",
            "start_year": 2015,
            "end_year": 2019,
            "grade": "8.5 CGPA",
            "tier": "tier_1",
        }
    ],
    "skills": [
        {"name": "Python", "proficiency": "expert", "endorsements": 45, "duration_months": 84},
        {"name": "embeddings", "proficiency": "advanced", "endorsements": 22, "duration_months": 36},
        {"name": "FAISS", "proficiency": "advanced", "endorsements": 15, "duration_months": 30},
        {"name": "ranking systems", "proficiency": "advanced", "endorsements": 10, "duration_months": 30},
        {"name": "NDCG", "proficiency": "intermediate", "endorsements": 5, "duration_months": 24},
    ],
    "certifications": [],
    "languages": [{"language": "English", "proficiency": "professional"}],
    "redrob_signals": {
        "profile_completeness_score": 90.0,
        "signup_date": "2024-01-01",
        "last_active_date": "2026-06-15",
        "open_to_work_flag": True,
        "profile_views_received_30d": 50,
        "applications_submitted_30d": 3,
        "recruiter_response_rate": 0.75,
        "avg_response_time_hours": 8.0,
        "skill_assessment_scores": {"Python": 88.0, "Machine Learning": 82.0},
        "connection_count": 500,
        "endorsements_received": 80,
        "notice_period_days": 30,
        "expected_salary_range_inr_lpa": {"min": 25, "max": 45},
        "preferred_work_mode": "hybrid",
        "willing_to_relocate": True,
        "github_activity_score": 78.0,
        "search_appearance_30d": 300,
        "saved_by_recruiters_30d": 8,
        "interview_completion_rate": 0.90,
        "offer_acceptance_rate": 0.75,
        "verified_email": True,
        "verified_phone": True,
        "linkedin_connected": True,
    },
}

WEAK_CANDIDATE = {
    "candidate_id": "CAND_0000002",
    "profile": {
        "current_title": "Marketing Manager",
        "years_of_experience": 1.5,
        "current_company": "TCS",
        "current_industry": "IT Services",
    },
    "career_history": [
        {
            "company": "TCS",
            "title": "Marketing Manager",
            "start_date": "2025-01-01",
            "end_date": None,
            "duration_months": 18,
            "is_current": True,
            "industry": "IT Services",
            "company_size": "10001+",
            "description": "Managed marketing campaigns and brand awareness.",
        }
    ],
    "education": [
        {
            "institution": "Unknown University",
            "degree": "B.Com",
            "field_of_study": "Commerce",
            "start_year": 2020,
            "end_year": 2023,
            "grade": None,
            "tier": "unknown",
        }
    ],
    "skills": [
        # Keyword stuffer: claims expert ML skills but no evidence
        {"name": "Machine Learning", "proficiency": "expert", "endorsements": 0, "duration_months": 2},
        {"name": "Python", "proficiency": "expert", "endorsements": 0, "duration_months": 3},
        {"name": "embeddings", "proficiency": "expert", "endorsements": 0, "duration_months": 1},
    ],
    "certifications": [],
    "languages": [{"language": "English", "proficiency": "professional"}],
    "redrob_signals": {
        "profile_completeness_score": 97.0,  # Suspiciously high
        "signup_date": "2025-01-01",
        "last_active_date": "2025-01-15",  # Old
        "open_to_work_flag": False,
        "profile_views_received_30d": 2,
        "applications_submitted_30d": 0,
        "recruiter_response_rate": 0.02,  # Very low
        "avg_response_time_hours": 500.0,
        "skill_assessment_scores": {},
        "connection_count": 50,
        "endorsements_received": 0,
        "notice_period_days": 120,
        "expected_salary_range_inr_lpa": {"min": 60, "max": 100},  # Unrealistic
        "preferred_work_mode": "remote",
        "willing_to_relocate": False,
        "github_activity_score": -1,
        "search_appearance_30d": 5,
        "saved_by_recruiters_30d": 0,
        "interview_completion_rate": 0.05,  # Very low
        "offer_acceptance_rate": -1,
        "verified_email": False,
        "verified_phone": False,
        "linkedin_connected": False,
    },
}


# ── Tests ──────────────────────────────────────────────────────────────────

class TestSkillScorer:
    def test_exact_match_scores_high(self):
        from src.skill_scorer import skill_match_score
        score = skill_match_score(IDEAL_CANDIDATE, SAMPLE_JD)
        assert score > 0.6, f"Ideal candidate skill score too low: {score}"

    def test_keyword_stuffer_penalized(self):
        from src.skill_scorer import skill_match_score
        score = skill_match_score(WEAK_CANDIDATE, SAMPLE_JD)
        # Should be low despite expert claims
        assert score < 0.6, f"Keyword stuffer score too high: {score}"

    def test_synonym_match_works(self):
        from src.skill_scorer import _find_skill_match
        # FAISS is a synonym for "vector databases"
        candidate_skills = [{"name": "FAISS", "proficiency": "advanced", "endorsements": 10, "duration_months": 20}]
        base, matched = _find_skill_match("vector databases", candidate_skills, [])
        assert base > 0.5, f"FAISS should match 'vector databases' as synonym, got {base}"
        assert matched is not None

    def test_career_description_fallback(self):
        from src.skill_scorer import _find_skill_match
        career = [{"description": "Built ranking systems using embeddings and vector search."}]
        base, matched = _find_skill_match("embeddings", [], career)
        assert base >= 0.4, f"Career description match should score >= 0.4, got {base}"


class TestTitleScorer:
    def test_direct_title_match(self):
        from src.title_scorer import title_career_fit_score
        score = title_career_fit_score(IDEAL_CANDIDATE, SAMPLE_JD)
        assert score > 0.7, f"ML Engineer candidate title score too low: {score}"

    def test_irrelevant_title_low(self):
        from src.title_scorer import title_career_fit_score
        score = title_career_fit_score(WEAK_CANDIDATE, SAMPLE_JD)
        assert score < 0.5, f"Marketing Manager title score too high: {score}"


class TestExperienceScorer:
    def test_experience_fit_formula(self):
        from src.experience_scorer import experience_fit
        # Sweet spot
        assert experience_fit(7.0, 5.0, 9.0) > 0.8
        # Underqualified
        assert experience_fit(2.0, 5.0, 9.0) < 0.5
        # Slightly underqualified
        assert 0.5 <= experience_fit(4.0, 5.0, 9.0) < 0.8
        # Overqualified
        assert experience_fit(15.0, 5.0, 9.0) >= 0.7

    def test_experience_fit_score(self):
        from src.experience_scorer import experience_fit_score
        score = experience_fit_score(IDEAL_CANDIDATE, SAMPLE_JD)
        assert score > 0.75, f"Ideal experience score too low: {score}"

        weak_score = experience_fit_score(WEAK_CANDIDATE, SAMPLE_JD)
        assert weak_score < 0.6, f"Weak candidate experience score too high: {weak_score}"


class TestEducationScorer:
    def test_tier1_cs_scores_high(self):
        from src.education_scorer import education_fit_score
        score = education_fit_score(IDEAL_CANDIDATE, SAMPLE_JD)
        assert score > 0.7, f"Tier-1 CS education score too low: {score}"

    def test_unrelated_degree_scores_low(self):
        from src.education_scorer import education_fit_score
        score = education_fit_score(WEAK_CANDIDATE, SAMPLE_JD)
        assert score < 0.6, f"Commerce degree score too high: {score}"


class TestBehavioralScorer:
    def test_ideal_behavioral_signals(self):
        from src.behavioral_scorer import behavioral_signals_score
        score = behavioral_signals_score(IDEAL_CANDIDATE["redrob_signals"])
        assert score > 0.6, f"Ideal behavioral score too low: {score}"

    def test_honeypot_detection(self):
        from src.behavioral_scorer import is_honeypot_candidate
        assert is_honeypot_candidate(WEAK_CANDIDATE["redrob_signals"]), \
            "Weak candidate should be flagged as honeypot"
        assert not is_honeypot_candidate(IDEAL_CANDIDATE["redrob_signals"]), \
            "Ideal candidate should not be flagged as honeypot"

    def test_ghost_profile_detection(self):
        from src.behavioral_scorer import is_ghost_profile
        # Ghost: high completeness, old activity
        ghost_signals = {**WEAK_CANDIDATE["redrob_signals"], "last_active_date": "2020-01-01"}
        assert is_ghost_profile(ghost_signals)
        # Not ghost: recent activity
        assert not is_ghost_profile(IDEAL_CANDIDATE["redrob_signals"])


class TestAvailabilityScorer:
    def test_ideal_availability(self):
        from src.availability_scorer import availability_fit_score
        score = availability_fit_score(IDEAL_CANDIDATE["redrob_signals"], SAMPLE_JD)
        assert score > 0.7, f"Ideal availability score too low: {score}"

    def test_long_notice_penalty(self):
        from src.availability_scorer import availability_fit_score
        signals_long_notice = {**IDEAL_CANDIDATE["redrob_signals"], "notice_period_days": 120}
        score = availability_fit_score(signals_long_notice, SAMPLE_JD)
        assert score < 0.90, f"Long notice period not penalized enough: {score}"


class TestScoringEngine:
    def test_ideal_scores_higher_than_weak(self):
        from src.scoring_engine import CandidateScoringEngine
        engine = CandidateScoringEngine()
        ideal_score, _ = engine.score(IDEAL_CANDIDATE, SAMPLE_JD)
        weak_score, _ = engine.score(WEAK_CANDIDATE, SAMPLE_JD)
        assert ideal_score > weak_score, \
            f"Ideal ({ideal_score}) should score higher than weak ({weak_score})"

    def test_score_in_valid_range(self):
        from src.scoring_engine import CandidateScoringEngine
        engine = CandidateScoringEngine()
        for candidate in [IDEAL_CANDIDATE, WEAK_CANDIDATE]:
            score, reasoning = engine.score(candidate, SAMPLE_JD)
            assert 0.20 <= score <= 0.99, f"Score out of range: {score}"
            assert len(reasoning) > 10, "Reasoning too short"

    def test_weights_sum_to_one(self):
        from src.scoring_engine import WEIGHTS
        total = sum(WEIGHTS.values())
        assert abs(total - 1.0) < 1e-9, f"Weights sum to {total}, not 1.0"

    def test_reasoning_format(self):
        from src.scoring_engine import CandidateScoringEngine
        engine = CandidateScoringEngine()
        _, reasoning = engine.score(IDEAL_CANDIDATE, SAMPLE_JD)
        # Should mention years of experience and response rate
        assert "yrs" in reasoning.lower() or "yr" in reasoning.lower()


if __name__ == "__main__":
    import unittest

    # Run basic smoke tests without pytest
    print("Running smoke tests...\n")

    from src.scoring_engine import CandidateScoringEngine, WEIGHTS

    print(f"Weights: {WEIGHTS}")
    print(f"Weight sum: {sum(WEIGHTS.values()):.4f}\n")

    engine = CandidateScoringEngine()

    ideal_score, ideal_reasoning = engine.score(IDEAL_CANDIDATE, SAMPLE_JD)
    print(f"Ideal candidate score: {ideal_score:.4f}")
    print(f"Reasoning: {ideal_reasoning}\n")

    weak_score, weak_reasoning = engine.score(WEAK_CANDIDATE, SAMPLE_JD)
    print(f"Weak candidate score: {weak_score:.4f}")
    print(f"Reasoning: {weak_reasoning}\n")

    assert ideal_score > weak_score, "FAIL: Ideal should score higher than weak"
    print("PASS: Ideal candidate scores higher than weak candidate")
    print("All smoke tests passed!")

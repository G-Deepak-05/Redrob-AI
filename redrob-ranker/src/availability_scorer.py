"""
availability_scorer.py — Availability and logistics fit scoring.

Considers:
  - Notice period (lower = better for eager hiring)
  - Work mode match (remote/hybrid/onsite/flexible)
  - Relocation willingness vs JD location requirement
  - Salary range compatibility
"""


def availability_fit_score(signals: dict, jd: dict) -> float:
    """
    Compute availability fit score (0–1).

    Starts at 1.0 and applies multiplicative penalties for mismatches.
    """
    if not signals:
        return 0.5

    score = 1.0

    # ── Notice Period ───────────────────────────────────────────────────────
    # JD explicitly wants sub-30-day notice and can buy out up to 30 days
    np_days = signals.get("notice_period_days", 60) or 60
    np_days = float(np_days)

    if np_days <= 15:
        score *= 1.0   # Ideal
    elif np_days <= 30:
        score *= 0.93  # Still acceptable
    elif np_days <= 60:
        score *= 0.80  # Manageable
    elif np_days <= 90:
        score *= 0.65  # Challenging
    else:
        score *= 0.50  # Long notice — significant drag

    # ── Work Mode Match ─────────────────────────────────────────────────────
    preferred_mode = (signals.get("preferred_work_mode") or "flexible").lower().strip()
    jd_mode = (jd.get("work_mode") or "flexible").lower().strip()

    if jd_mode == "flexible" or preferred_mode == "flexible":
        score *= 1.0   # Flexible always matches
    elif preferred_mode == jd_mode:
        score *= 1.0   # Perfect match
    elif (jd_mode == "hybrid" and preferred_mode in ("remote", "onsite")) or \
         (jd_mode == "remote" and preferred_mode == "hybrid") or \
         (jd_mode == "onsite" and preferred_mode == "hybrid"):
        score *= 0.80  # Partial mismatch
    else:
        score *= 0.70  # Hard mismatch

    # ── Relocation ──────────────────────────────────────────────────────────
    jd_location = jd.get("location")
    willing_to_relocate = signals.get("willing_to_relocate", True)

    if jd_location and not willing_to_relocate:
        score *= 0.85  # Soft penalty — not a dealbreaker per JD spec

    # ── Salary Fit ──────────────────────────────────────────────────────────
    salary_budget = jd.get("salary_budget_lpa")
    if salary_budget:
        try:
            budget_min, budget_max = float(salary_budget[0]), float(salary_budget[1])
            cand_salary = signals.get("expected_salary_range_inr_lpa", {}) or {}
            cand_min = float(cand_salary.get("min", 0) or 0)
            cand_max = float(cand_salary.get("max", budget_max) or budget_max)

            # Check for overlap
            if cand_min > budget_max * 1.2:
                score *= 0.50  # Candidate wants much more than budget
            elif cand_min > budget_max:
                score *= 0.70  # Above budget
            elif cand_max < budget_min * 0.6:
                score *= 0.85  # Below budget (may not be motivated)
        except (TypeError, ValueError, IndexError):
            pass  # Can't parse salary, skip penalty

    return min(1.0, max(0.0, score))

"""
experience_scorer.py — Years-of-experience fit scoring.

Uses a continuous piecewise function:
  < 75% of min_exp  → 0.2  (seriously underqualified)
  75%–100% of min   → 0.5 + 0.3*(actual/min)  (below par, partial credit)
  min to 1.3×pref   → 0.8 + 0.2*(above min / range)  (sweet spot)
  > 1.3×pref        → penalty for overqualification (may leave)

Additionally, product-company experience is weighted more than consulting
experience per the JD's explicit guidance.
"""

from typing import Optional


def experience_fit(
    years_actual: float,
    years_min: float,
    years_preferred: float,
) -> float:
    """
    Core experience fit formula.

    Args:
        years_actual: candidate's actual years of experience
        years_min: minimum years required by JD
        years_preferred: ideal/preferred years from JD

    Returns:
        Score between 0.0 and 1.0
    """
    if years_min <= 0:
        years_min = 2.0
    if years_preferred <= years_min:
        years_preferred = years_min + 2.0

    if years_actual < years_min * 0.75:
        return 0.2  # Seriously underqualified

    elif years_actual < years_min:
        # Below minimum but > 75% — give partial credit
        return 0.5 + 0.3 * (years_actual / years_min)

    elif years_actual <= years_preferred * 1.3:
        # Sweet spot: scale from 0.8 → 1.0
        denom = years_preferred - years_min + 0.01
        return 0.8 + 0.2 * ((years_actual - years_min) / denom)

    else:
        # Overqualified — slight penalty
        excess = years_actual - years_preferred * 1.3
        penalty = 0.02 * excess
        return max(0.7, 1.0 - penalty)


def _estimate_product_experience_ratio(candidate: dict) -> float:
    """
    Estimate what fraction of career was at product companies vs consulting.

    Product companies → weight 1.0
    Consulting firms → weight 0.5 (per JD's explicit guidance)
    Returns ratio: 0.0 = all consulting, 1.0 = all product company
    """
    CONSULTING_KEYWORDS = {
        "tcs", "tata consultancy", "infosys", "wipro", "accenture",
        "cognizant", "capgemini", "hcl", "tech mahindra", "mphasis",
        "hexaware", "ltimindtree", "mindtree", "lt infotech", "atos",
        "dxc", "kpmg", "deloitte", "pwc", "ernst",
    }

    career_history = candidate.get("career_history", [])
    if not career_history:
        return 0.8  # Assume mostly product company if no history

    product_months = 0
    consulting_months = 0

    for job in career_history:
        months = job.get("duration_months", 12)
        company = (job.get("company") or "").lower()
        is_consulting = any(kw in company for kw in CONSULTING_KEYWORDS)
        if is_consulting:
            consulting_months += months
        else:
            product_months += months

    total = product_months + consulting_months
    if total == 0:
        return 0.8

    return product_months / total


def experience_fit_score(candidate: dict, jd: dict) -> float:
    """
    Compute experience fit score (0–1).

    Adjusts the raw experience score by the fraction of career spent at
    product companies vs consulting firms.
    """
    years_actual = candidate.get("profile", {}).get("years_of_experience", 0.0)
    years_min = jd.get("min_experience_years") or 5.0
    years_preferred = jd.get("preferred_experience_years") or 7.0

    # Clamp to reasonable values
    years_min = float(years_min) if years_min else 5.0
    years_preferred = float(years_preferred) if years_preferred else 7.0

    raw_score = experience_fit(years_actual, years_min, years_preferred)

    # Adjust for product vs consulting ratio
    # A full consulting background gets a 0.85× multiplier on experience score
    # (consulting experience is less relevant per JD)
    product_ratio = _estimate_product_experience_ratio(candidate)
    consulting_penalty = 1.0 - (1.0 - product_ratio) * 0.15
    adjusted_score = raw_score * consulting_penalty

    return min(1.0, adjusted_score)

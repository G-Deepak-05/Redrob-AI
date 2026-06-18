"""
behavioral_scorer.py — Redrob platform signals scoring.

Composite score from 5 sub-components:
  1. Openness & Availability (30%)
  2. Recruiter Responsiveness (25%)
  3. Interview & Offer Reliability (20%)
  4. Platform Engagement & Verification (15%)
  5. Technical Activity / GitHub (10%)

Also applies honeypot/ghost profile detection.
"""


def behavioral_signals_score(signals: dict) -> float:
    """
    Compute behavioral signals score (0–1) from redrob_signals dict.

    Handles missing or malformed signal values gracefully.
    """
    if not signals:
        return 0.3  # No signals — neutral-low

    score = 0.0

    # ── 1. Openness & Availability (30%) ───────────────────────────────────
    openness = 0.0
    if signals.get("open_to_work_flag", False):
        openness += 0.5

    apps_30d = signals.get("applications_submitted_30d", 0) or 0
    openness += min(0.3, apps_30d * 0.1)

    completeness = signals.get("profile_completeness_score", 0) or 0
    if completeness > 80:
        openness += 0.2

    score += 0.30 * min(1.0, openness)

    # ── 2. Recruiter Responsiveness (25%) ──────────────────────────────────
    rr = signals.get("recruiter_response_rate", 0.0) or 0.0
    rt = signals.get("avg_response_time_hours", 240) or 240
    rt_score = max(0.0, 1.0 - (rt / 240))  # <10h = best, >240h = 0

    responsiveness = rr * 0.7 + rt_score * 0.3
    score += 0.25 * responsiveness

    # ── 3. Interview & Offer Reliability (20%) ─────────────────────────────
    interview_rate = signals.get("interview_completion_rate", 0.5) or 0.5
    offer_rate = signals.get("offer_acceptance_rate", -1)
    if offer_rate is None:
        offer_rate = -1

    reliability = interview_rate * 0.6
    if offer_rate != -1 and offer_rate >= 0:
        reliability += float(offer_rate) * 0.4
    else:
        reliability += 0.2  # Neutral if no offer history

    score += 0.20 * min(1.0, reliability)

    # ── 4. Platform Engagement & Verification (15%) ────────────────────────
    engagement = 0.0
    if signals.get("verified_email", False):
        engagement += 0.3
    if signals.get("verified_phone", False):
        engagement += 0.3
    if signals.get("linkedin_connected", False):
        engagement += 0.2

    saved_30d = signals.get("saved_by_recruiters_30d", 0) or 0
    engagement += min(0.2, saved_30d * 0.05)

    score += 0.15 * min(1.0, engagement)

    # ── 5. Technical Activity / GitHub (10%) ───────────────────────────────
    gh = signals.get("github_activity_score", -1)
    if gh is None or gh == -1:
        gh = 0.0  # No GitHub linked = 0, not penalized
    else:
        gh = float(gh)

    tech_activity = gh / 100.0
    score += 0.10 * tech_activity

    return min(1.0, score)


def is_ghost_profile(signals: dict) -> bool:
    """
    Detect ghost profiles: high completeness but very old last activity.

    Returns True if the candidate appears to be an inactive/ghost profile.
    """
    from datetime import date, datetime

    if not signals:
        return False

    completeness = signals.get("profile_completeness_score", 0) or 0
    last_active_str = signals.get("last_active_date", "")

    if not last_active_str:
        return False

    try:
        last_active = datetime.strptime(last_active_str, "%Y-%m-%d").date()
        days_since = (date.today() - last_active).days
    except ValueError:
        return False

    # Ghost: high completeness but over a year inactive
    return completeness > 95 and days_since > 365


def is_honeypot_candidate(signals: dict) -> bool:
    """
    Detect honeypot/unreliable candidates via behavioral red flags.

    The JD challenge explicitly warns about honeypots.
    Pattern: perfect profile completeness + extremely low engagement signals
    """
    if not signals:
        return False

    completeness = signals.get("profile_completeness_score", 0) or 0
    rr = signals.get("recruiter_response_rate", 1.0) or 1.0
    ir = signals.get("interview_completion_rate", 1.0) or 1.0

    return completeness > 95 and rr < 0.05 and ir < 0.1

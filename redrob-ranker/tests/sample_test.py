"""
sample_test.py — End-to-end test on sample_candidates.json.

Loads 50 sample candidates, runs the full scoring pipeline,
verifies output CSV, and prints top 10 with component scores.

Run with: python tests/sample_test.py <path_to_sample_candidates.json> <path_to_jd.docx>
"""

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def run_sample_test(sample_candidates_path: str, jd_path: str, output_path: str = "test_output.csv"):
    """Run end-to-end test on sample candidates."""

    print("=" * 60)
    print("SAMPLE END-TO-END TEST")
    print("=" * 60)

    # ── Load JD ─────────────────────────────────────────────────────────────
    from src.jd_parser import parse_job_description
    print("\n[1/4] Loading JD...")
    jd = parse_job_description(jd_path)
    print(f"      Role: {jd.get('role_title')}")
    print(f"      Required skills: {jd.get('required_skills', [])}")

    # ── Load candidates ──────────────────────────────────────────────────────
    from src.utils import load_json_candidates, write_submission_csv
    print(f"\n[2/4] Loading sample candidates from {sample_candidates_path}...")
    candidates = load_json_candidates(sample_candidates_path)
    print(f"      Loaded {len(candidates)} candidates")

    # ── Score all candidates ─────────────────────────────────────────────────
    from src.scoring_engine import CandidateScoringEngine
    engine = CandidateScoringEngine()

    print(f"\n[3/4] Scoring {len(candidates)} candidates...")
    scored = []
    for candidate in candidates:
        final_score, component_scores = engine._compute_scores(candidate, jd)
        reasoning = engine._build_reasoning(candidate, jd, component_scores)
        scored.append({
            "candidate_id": candidate["candidate_id"],
            "score": final_score,
            "reasoning": reasoning,
            "component_scores": component_scores,
            "candidate": candidate,
        })

    # Sort by score desc, tie-break by candidate_id asc
    scored.sort(key=lambda x: (-x["score"], x["candidate_id"]))

    # Assign ranks
    n_output = min(len(scored), 100)
    rows = []
    for rank_idx, item in enumerate(scored[:n_output], 1):
        rows.append({
            "candidate_id": item["candidate_id"],
            "rank": rank_idx,
            "score": item["score"],
            "reasoning": item["reasoning"],
        })

    # ── Write CSV ────────────────────────────────────────────────────────────
    print(f"\n[4/4] Writing output to {output_path}...")
    write_submission_csv(rows, output_path)

    # ── Print Top 10 ─────────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print(f"TOP 10 CANDIDATES (out of {len(candidates)} sample)")
    print("=" * 80)

    for item in scored[:10]:
        rank = rows[scored[:10].index(item)]["rank"]
        print(f"\nRank #{rank} | {item['candidate_id']} | Score: {item['score']:.4f}")
        print(f"  Title: {item['candidate']['profile']['current_title']}")
        print(f"  YoE: {item['candidate']['profile']['years_of_experience']:.1f} years")
        print(f"  Reasoning: {item['reasoning']}")
        print(f"  Components:")
        for k, v in item["component_scores"].items():
            bar = "█" * int(v * 20)
            print(f"    {k:<22}: {v:.3f} {bar}")

    # ── Validation ───────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("VALIDATION CHECKS")
    print("=" * 60)

    errors = []

    # Check row count (<=100 for sample, since we may have <100 candidates)
    if len(rows) > 100:
        errors.append(f"Too many rows: {len(rows)}")
    print(f"[{'✓' if not any('Too many' in e for e in errors) else '✗'}] Row count: {len(rows)}")

    # Check ranks are 1..N unique
    ranks = [r["rank"] for r in rows]
    if sorted(ranks) != list(range(1, len(rows) + 1)):
        errors.append("Ranks are not sequential 1..N")
    print(f"[{'✓' if len(errors) == 0 else '✗'}] Ranks 1..{len(rows)} sequential: OK")

    # Check scores non-increasing
    scores = [r["score"] for r in rows]
    score_ok = all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1))
    if not score_ok:
        errors.append("Scores not non-increasing")
    print(f"[{'✓' if score_ok else '✗'}] Scores non-increasing: {'OK' if score_ok else 'FAIL'}")

    # Check candidate_id format
    import re
    id_pattern = re.compile(r"^CAND_[0-9]{7}$")
    bad_ids = [r["candidate_id"] for r in rows if not id_pattern.match(r["candidate_id"])]
    if bad_ids:
        errors.append(f"Bad IDs: {bad_ids[:5]}")
    print(f"[{'✓' if not bad_ids else '✗'}] Candidate ID format: {'OK' if not bad_ids else 'FAIL'}")

    # Score range
    in_range = all(0.0 <= r["score"] <= 1.0 for r in rows)
    print(f"[{'✓' if in_range else '✗'}] Scores in [0,1]: {'OK' if in_range else 'FAIL'}")

    if errors:
        print(f"\n[FAIL] {len(errors)} error(s):")
        for e in errors:
            print(f"  - {e}")
    else:
        print(f"\n[PASS] All validation checks passed!")

    print("=" * 60)
    return len(errors) == 0


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python tests/sample_test.py <sample_candidates.json> <job_description.docx> [output.csv]")
        sys.exit(1)

    sample_path = sys.argv[1]
    jd_path = sys.argv[2]
    out_path = sys.argv[3] if len(sys.argv) > 3 else "test_output.csv"

    success = run_sample_test(sample_path, jd_path, out_path)
    sys.exit(0 if success else 1)

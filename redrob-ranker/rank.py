#!/usr/bin/env python3
"""
rank.py — Main entrypoint for the Redrob Intelligent Candidate Ranking System.

Usage:
    python rank.py --candidates <candidates.jsonl> --jd <job_description.docx> --out <output.csv>

Example:
    python rank.py \\
        --candidates data/candidates.jsonl \\
        --jd data/job_description.docx \\
        --out submission.csv

What it does:
    1. Parse the JD (LLM call, cached)
    2. Stream-read candidates.jsonl line by line (O(1) memory)
    3. Score each candidate and maintain a top-100 min-heap
    4. Generate reasoning strings for top 100
    5. Write submission CSV
    6. Validate the submission
    7. Print summary stats
"""

import argparse
import heapq
import sys
import time
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.jd_parser import parse_job_description
from src.scoring_engine import CandidateScoringEngine
from src.utils import stream_jsonl, load_json_candidates, write_submission_csv, build_top_n_from_heap

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False


def parse_args():
    parser = argparse.ArgumentParser(
        description="Redrob Intelligent Candidate Ranking System"
    )
    parser.add_argument(
        "--candidates", "-c",
        required=True,
        help="Path to candidates.jsonl (or sample_candidates.json)"
    )
    parser.add_argument(
        "--jd", "-j",
        required=True,
        help="Path to job_description.docx"
    )
    parser.add_argument(
        "--out", "-o",
        default="submission.csv",
        help="Output CSV path (default: submission.csv)"
    )
    parser.add_argument(
        "--top-n", "-n",
        type=int,
        default=100,
        help="Number of top candidates to output (default: 100)"
    )
    parser.add_argument(
        "--refresh-jd",
        action="store_true",
        help="Force re-parse the JD even if cache exists"
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        default=True,
        help="Run validate_submission.py after writing output (default: True)"
    )
    return parser.parse_args()


def rank_candidates(
    candidates_path: str,
    jd: dict,
    top_n: int = 100,
) -> list:
    """
    Score all candidates and return top-N as a sorted heap result.

    Uses O(n log top_n) time and O(top_n) space — safe for 100K+ candidates.

    Returns:
        Sorted list of (score, candidate_id, candidate_data, component_scores)
        ordered by score descending (best first)
    """
    engine = CandidateScoringEngine()
    heap = []  # min-heap of (score, counter, candidate_id, candidate_data, component_scores)
    # NOTE: 'counter' is used as tiebreaker to avoid comparing dicts when scores are equal

    # Determine file format
    path = Path(candidates_path)
    is_jsonl = path.suffix.lower() == ".jsonl"

    # Count lines for progress bar (JSONL only)
    total_lines = None
    if is_jsonl and HAS_TQDM:
        print("Counting candidates...")
        with open(candidates_path, "r") as f:
            total_lines = sum(1 for _ in f)
        print(f"Total candidates: {total_lines:,}")

    # Stream candidates
    if is_jsonl:
        candidate_iter = stream_jsonl(candidates_path)
    else:
        # JSON array format (sample_candidates.json)
        candidates_list = load_json_candidates(candidates_path)
        candidate_iter = iter(candidates_list)
        total_lines = len(candidates_list)

    if HAS_TQDM and total_lines:
        candidate_iter = tqdm(candidate_iter, total=total_lines, desc="Scoring", unit="candidates")

    processed = 0
    errors = 0
    counter = 0  # Monotonically increasing tiebreaker

    for candidate in candidate_iter:
        try:
            score, component_scores_raw = engine._compute_scores(candidate, jd)
            cid = candidate["candidate_id"]

            # Use (score, counter, cid, ...) so Python never compares dicts
            # Counter ensures stable ordering for equal scores
            entry = (score, counter, cid, candidate, component_scores_raw)
            counter += 1

            if len(heap) < top_n:
                heapq.heappush(heap, entry)
            elif score > heap[0][0]:
                heapq.heapreplace(heap, entry)

            processed += 1

        except Exception as e:
            errors += 1
            if errors <= 5:
                cid = candidate.get("candidate_id", "?")
                print(f"\n[Warning] Error scoring {cid}: {e}", file=sys.stderr)

    if HAS_TQDM and hasattr(candidate_iter, "close"):
        candidate_iter.close()

    print(f"\nProcessed {processed:,} candidates ({errors} errors)")

    # Sort heap → final ranked list: score desc, then candidate_id asc (tie-break)
    sorted_results = sorted(heap, key=lambda x: (-x[0], x[2]))
    return sorted_results


def build_submission_rows(sorted_results: list, jd: dict, engine: CandidateScoringEngine) -> list[dict]:
    """Convert sorted heap results into submission row dicts."""
    rows = []
    for rank_idx, (score, counter, cid, candidate, component_scores) in enumerate(sorted_results, 1):
        reasoning = engine._build_reasoning(candidate, jd, component_scores)
        rows.append({
            "candidate_id": cid,
            "rank": rank_idx,
            "score": score,
            "reasoning": reasoning,
        })
    return rows


def print_summary(rows: list, total_processed: int, elapsed: float):
    """Print a summary of the ranking results."""
    print("\n" + "=" * 65)
    print("  REDROB RANKING COMPLETE")
    print("=" * 65)
    print(f"  Total candidates processed : {total_processed:,}")
    print(f"  Time taken                 : {elapsed:.1f}s")

    if rows:
        top_score = rows[0]["score"]
        bot_score = rows[-1]["score"]
        print(f"  Score range (top 100)      : {top_score:.4f} → {bot_score:.4f}")

    print("\n  TOP 10 CANDIDATES:")
    print(f"  {'Rank':<5} {'ID':<14} {'Score':<8} {'Reasoning'}")
    print(f"  {'-'*4:<5} {'-'*13:<14} {'-'*7:<8} {'-'*40}")
    for row in rows[:10]:
        reasoning_short = row["reasoning"][:55] + "..." if len(row["reasoning"]) > 55 else row["reasoning"]
        print(f"  {row['rank']:<5} {row['candidate_id']:<14} {row['score']:<8.4f} {reasoning_short}")
    print("=" * 65)


def main():
    args = parse_args()
    start_time = time.time()

    # ── Step 1: Parse JD ────────────────────────────────────────────────────
    print("\n[1/4] Parsing Job Description...")
    jd = parse_job_description(args.jd, force_refresh=args.refresh_jd)
    print(f"      Role: {jd.get('role_title', 'N/A')}")
    print(f"      Required skills: {len(jd.get('required_skills', []))}")
    print(f"      Experience: {jd.get('min_experience_years', '?')}–{jd.get('preferred_experience_years', '?')} years")
    print(f"      Work mode: {jd.get('work_mode', 'N/A')}")

    # ── Step 2: Score Candidates ─────────────────────────────────────────────
    print(f"\n[2/4] Scoring candidates from: {args.candidates}")
    engine = CandidateScoringEngine()
    sorted_results = rank_candidates(args.candidates, jd, top_n=args.top_n)

    total_processed = sum(1 for _ in open(args.candidates)) if args.candidates.endswith(".jsonl") else \
        len(sorted_results)  # approximate

    # ── Step 3: Build Output Rows ────────────────────────────────────────────
    print(f"\n[3/4] Building submission rows...")
    rows = build_submission_rows(sorted_results, jd, engine)

    # ── Step 4: Write CSV ────────────────────────────────────────────────────
    print(f"\n[4/4] Writing submission to: {args.out}")
    write_submission_csv(rows, args.out)

    elapsed = time.time() - start_time

    # ── Summary ──────────────────────────────────────────────────────────────
    print_summary(rows, len(sorted_results), elapsed)

    # ── Validate ─────────────────────────────────────────────────────────────
    if args.validate:
        print("\n[Validating submission...]")
        try:
            # Find validate_submission.py in known locations
            validate_candidates = [
                Path(args.candidates).parent / "validate_submission.py",
                Path(__file__).parent / "validate_submission.py",
                Path("validate_submission.py"),
            ]
            validate_script = None
            for p in validate_candidates:
                if p.exists():
                    validate_script = str(p)
                    break

            if validate_script:
                import subprocess
                result = subprocess.run(
                    [sys.executable, validate_script, args.out],
                    capture_output=True, text=True
                )
                if result.returncode == 0:
                    print(f"[✓] Validation PASSED: {result.stdout.strip()}")
                else:
                    print(f"[✗] Validation FAILED:\n{result.stdout}\n{result.stderr}")
            else:
                print("[!] validate_submission.py not found, skipping validation")
        except Exception as e:
            print(f"[!] Validation error: {e}")

    print(f"\nOutput written to: {args.out}")


if __name__ == "__main__":
    main()

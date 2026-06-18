"""
utils.py — Shared helper utilities for the Redrob Ranker.

Includes:
  - JSONL stream reader
  - CSV writer
  - Recency/activity scoring
  - Heap utilities
"""

import csv
import json
from datetime import date, datetime
from pathlib import Path
from typing import Generator, Iterator


# ---------------------------------------------------------------------------
# JSONL Stream Reader
# ---------------------------------------------------------------------------

def stream_jsonl(path: str) -> Generator[dict, None, None]:
    """
    Stream-read a JSONL file line by line.

    Does NOT load the entire file into memory — safe for 500MB+ files.

    Args:
        path: Path to the .jsonl file

    Yields:
        Parsed dict for each line (skips blank lines and malformed JSON)
    """
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                # Skip malformed lines silently (log if verbose mode added)
                continue


def load_json_candidates(path: str) -> list[dict]:
    """
    Load a JSON array of candidates (e.g. sample_candidates.json).

    Args:
        path: Path to the .json file

    Returns:
        List of candidate dicts
    """
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Recency / Activity Score
# ---------------------------------------------------------------------------

def recency_score(signals: dict) -> float:
    """
    Score how recently active the candidate is on the Redrob platform.

    Returns:
        1.0  → active within 7 days
        0.85 → active within 30 days
        0.65 → active within 90 days
        0.40 → active within 180 days
        0.20 → older
    """
    if not signals:
        return 0.40

    last_active_str = signals.get("last_active_date", "")
    if not last_active_str:
        return 0.40

    try:
        last_active = datetime.strptime(last_active_str, "%Y-%m-%d").date()
        days_since = (date.today() - last_active).days
    except ValueError:
        return 0.40

    if days_since <= 7:
        return 1.0
    elif days_since <= 30:
        return 0.85
    elif days_since <= 90:
        return 0.65
    elif days_since <= 180:
        return 0.40
    else:
        return 0.20


# ---------------------------------------------------------------------------
# CSV Writer
# ---------------------------------------------------------------------------

def write_submission_csv(results: list[dict], output_path: str) -> None:
    """
    Write ranked results to a submission CSV file.

    Args:
        results: List of dicts with keys: candidate_id, rank, score, reasoning
                 Must be sorted by rank ascending (rank 1 = best).
        output_path: Path where the CSV will be written.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_MINIMAL)
        # Header
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        # Data rows
        for row in results:
            reasoning = row["reasoning"]
            # Ensure reasoning is clean — no internal newlines
            reasoning = reasoning.replace("\n", " ").replace("\r", " ")
            # Truncate if very long
            if len(reasoning) > 300:
                reasoning = reasoning[:297] + "..."
            writer.writerow([
                row["candidate_id"],
                int(row["rank"]),
                f"{row['score']:.4f}",
                reasoning,
            ])


# ---------------------------------------------------------------------------
# Heap Utilities
# ---------------------------------------------------------------------------

def build_top_n_from_heap(heap: list, n: int = 100) -> list[dict]:
    """
    Convert the min-heap into a sorted top-N list (score descending).

    Heap entries are tuples: (score, candidate_id, candidate_data, component_scores)

    Returns:
        List of dicts sorted by score desc, then candidate_id asc (tie-break)
    """
    import heapq

    # Extract all items from heap (destructive — heap becomes empty)
    items = []
    while heap:
        items.append(heapq.heappop(heap))

    # Sort by score descending; tie-break by candidate_id ascending
    items.sort(key=lambda x: (-x[0], x[1]))

    return items[:n]

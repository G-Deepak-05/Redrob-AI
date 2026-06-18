"""
jd_parser.py — Parse the Job Description docx into a structured dict.

Uses python-docx to extract raw text, then calls Anthropic claude-sonnet-4-5
to extract structured fields. Result is cached to jd_parsed.json so the
LLM is called exactly once.
"""

import json
import os
from pathlib import Path
from typing import Optional

from docx import Document


CACHE_PATH = Path(__file__).parent.parent / "jd_parsed.json"


def _read_docx(docx_path: str) -> str:
    """Extract all text from a .docx file."""
    doc = Document(docx_path)
    paragraphs = []
    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            paragraphs.append(text)
    # Also extract from tables if any
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                text = cell.text.strip()
                if text:
                    paragraphs.append(text)
    return "\n".join(paragraphs)


def _parse_with_llm(raw_text: str) -> dict:
    """Call Anthropic Claude to extract structured JD fields."""
    import anthropic

    client = anthropic.Anthropic()

    prompt = f"""You are an expert recruiter and technical HR consultant. Analyze the following job description and extract structured information.

Return ONLY a valid JSON object with these exact keys (no markdown, no explanation, just the raw JSON):

{{
  "role_title": "exact job title being hired for",
  "required_skills": ["list", "of", "must-have", "technical", "skills"],
  "preferred_skills": ["list", "of", "nice-to-have", "skills"],
  "min_experience_years": 5,
  "preferred_experience_years": 7,
  "required_education": "minimum degree requirement as string",
  "preferred_institutions": ["any", "tier", "or", "institution", "preferences"],
  "work_mode": "remote|hybrid|onsite|flexible",
  "location": "preferred candidate location if specified, else null",
  "salary_budget_lpa": null,
  "industry_preference": ["preferred", "industry", "backgrounds"],
  "seniority_level": "junior|mid|senior|lead|manager",
  "key_responsibilities": ["list", "of", "main", "responsibilities"],
  "behavioral_signals_wanted": ["responsive", "active job seeker", "fast joiner", "etc"],
  "disqualifiers": ["things that explicitly disqualify a candidate"],
  "consulting_firms_penalize": true,
  "raw_text": "first 500 chars of raw JD for semantic fallback"
}}

Important notes:
- For "required_skills": only include skills explicitly stated as required/must-have
- For "preferred_skills": include nice-to-have or preferred skills
- For "min_experience_years" and "preferred_experience_years": extract the numeric range
- For "behavioral_signals_wanted": infer from the JD tone (e.g. "active on platform", "fast response", etc.)
- For "disqualifiers": list any explicitly mentioned disqualifying criteria
- For "consulting_firms_penalize": true if JD explicitly discourages consulting firm backgrounds
- The "raw_text" should be the first 500 characters of the raw text

JOB DESCRIPTION:
{raw_text}
"""

    message = client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=2000,
        messages=[{"role": "user", "content": prompt}],
    )

    response_text = message.content[0].text.strip()

    # Remove markdown code fences if present
    if response_text.startswith("```"):
        lines = response_text.split("\n")
        lines = [l for l in lines if not l.startswith("```")]
        response_text = "\n".join(lines)

    parsed = json.loads(response_text)

    # Ensure raw_text is full text (LLM may truncate it)
    parsed["raw_text"] = raw_text

    return parsed


def _parse_fallback(raw_text: str) -> dict:
    """Rule-based fallback if LLM call fails."""
    import re

    # Detect experience range
    exp_matches = re.findall(r"(\d+)[\s\-–]+(\d+)\s*years?", raw_text, re.IGNORECASE)
    min_exp = int(exp_matches[0][0]) if exp_matches else 5
    pref_exp = int(exp_matches[0][1]) if exp_matches else 9

    return {
        "role_title": "ML Engineer",
        "required_skills": [
            "embeddings", "vector databases", "Python", "ranking systems",
            "evaluation frameworks", "NDCG", "hybrid search", "Elasticsearch"
        ],
        "preferred_skills": [
            "LLM fine-tuning", "learning-to-rank", "LoRA", "QLoRA",
            "distributed systems", "open-source contributions"
        ],
        "min_experience_years": min_exp,
        "preferred_experience_years": pref_exp,
        "required_education": "B.Tech or equivalent",
        "preferred_institutions": [],
        "work_mode": "hybrid",
        "location": "Pune or Noida",
        "salary_budget_lpa": None,
        "industry_preference": ["Product company", "AI/ML", "HR Tech"],
        "seniority_level": "senior",
        "key_responsibilities": [
            "Build ranking and retrieval systems",
            "Ship v2 ranking system",
            "Set up evaluation infrastructure",
            "Mentor engineers",
            "Work on candidate-JD matching at scale"
        ],
        "behavioral_signals_wanted": [
            "active on platform", "fast response", "production-focused",
            "open to work", "willing to relocate"
        ],
        "disqualifiers": [
            "pure research roles without production deployment",
            "only LangChain experience under 12 months",
            "no production code in last 18 months",
            "only consulting firm background"
        ],
        "consulting_firms_penalize": True,
        "raw_text": raw_text,
    }


def parse_job_description(docx_path: str, force_refresh: bool = False) -> dict:
    """
    Parse a job description docx file into a structured dict.

    Results are cached to jd_parsed.json. Pass force_refresh=True to re-run
    the LLM call even if a cache exists.

    Args:
        docx_path: Path to the .docx file
        force_refresh: If True, ignore cache and re-parse

    Returns:
        Structured dict with JD fields
    """
    # Check cache
    if not force_refresh and CACHE_PATH.exists():
        print(f"[JD Parser] Loading cached JD from {CACHE_PATH}")
        with open(CACHE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)

    print(f"[JD Parser] Parsing {docx_path} ...")
    raw_text = _read_docx(docx_path)
    print(f"[JD Parser] Extracted {len(raw_text)} chars from docx")

    # Try LLM parse, fallback to rules if API key not set or error
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if api_key:
        try:
            print("[JD Parser] Calling Claude API for structured extraction ...")
            jd = _parse_with_llm(raw_text)
            print("[JD Parser] LLM extraction successful")
        except Exception as e:
            print(f"[JD Parser] LLM call failed ({e}), using fallback parser")
            jd = _parse_fallback(raw_text)
    else:
        print("[JD Parser] No ANTHROPIC_API_KEY found, using fallback parser")
        jd = _parse_fallback(raw_text)

    # Cache result
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(jd, f, indent=2, ensure_ascii=False)
    print(f"[JD Parser] Cached parsed JD to {CACHE_PATH}")

    return jd


if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "job_description.docx"
    jd = parse_job_description(path, force_refresh=True)
    print("\n=== PARSED JD ===")
    print(json.dumps({k: v for k, v in jd.items() if k != "raw_text"}, indent=2))

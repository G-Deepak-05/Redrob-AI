# Redrob Intelligent Candidate Ranking System

A production-quality AI system for the **Redrob India Runs Data & AI Challenge** that ranks the top 100 best-fit candidates for a given job description — the way an expert recruiter would.

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Set API Key (for LLM-enhanced JD parsing — one-time only)

```bash
export ANTHROPIC_API_KEY=your_key_here
```

### 3. Prepare Data

Copy your data files to the `data/` directory:
```
data/
├── candidates.jsonl        # Full dataset (~100K candidates)
├── job_description.docx    # Job description
└── (sample_candidates.json # Optional, for testing)
```

### 4. Run the Ranker

```bash
python rank.py \
    --candidates data/candidates.jsonl \
    --jd data/job_description.docx \
    --out submission.csv
```

### 5. Test on Sample Data

```bash
# End-to-end test on 50 sample candidates
python tests/sample_test.py \
    data/sample_candidates.json \
    data/job_description.docx \
    test_output.csv
```

### 6. Run Unit Tests

```bash
python -m pytest tests/test_scoring_engine.py -v
```

---

## Architecture

```
Job Description (.docx)
        │
        ▼
   JD Parser (src/jd_parser.py)
   [LLM: Claude, one-time, cached]
        │
        ▼ Structured JD dict
        │
        ├──────────────────────────────────────┐
        │                                      │
candidates.jsonl (streamed)           Scoring Engine
[100K candidates, O(1) memory]        (src/scoring_engine.py)
        │                                      │
        └──────────────────────────────────────┘
                          │
                          ▼
              ┌─────────────────────┐
              │   7 Sub-Scorers     │
              │ ─────────────────── │
              │ 1. skill_match 28%  │
              │ 2. title_career 22% │
              │ 3. experience  12%  │
              │ 4. education   08%  │
              │ 5. behavioral  18%  │
              │ 6. availability 07% │
              │ 7. recency     05%  │
              └─────────────────────┘
                          │
                          ▼
              Min-Heap (size 100)
              O(n log 100) time
                          │
                          ▼
              submission.csv (validated)
```

---

## Scoring Approach

### Why Not Keyword Matching?

Simple keyword matching fails because:
1. **Synonym blindness** — "FAISS" ≠ "vector database" to a regex, but they're the same thing
2. **No trust validation** — claiming "expert Python" with 0 endorsements and 2 months use is a red flag
3. **Context-free** — a "Marketing Manager" listing ML skills should rank near-zero regardless

### 7-Component Weighted Score

| Component | Weight | What It Captures |
|-----------|--------|------------------|
| `skill_match` | 28% | Semantic skill matching with trust multipliers |
| `title_career_fit` | 22% | Role relevance + career trajectory |
| `experience_fit` | 12% | Years of experience vs JD sweet spot |
| `education_fit` | 8% | Degree level, field relevance, institution tier |
| `behavioral_signals` | 18% | Redrob platform signals (responsiveness, reliability) |
| `availability_fit` | 7% | Notice period, work mode, salary compatibility |
| `recency_activity` | 5% | How recently active on platform |

### Skill Matching (Anti-Stuffing)

```
Score Hierarchy:
  Exact match              → base 1.0
  Semantic synonym match   → base 0.6–0.9 (e.g. FAISS ↔ "vector databases")
  Career description match → base 0.4
  No match                 → 0.0

Trust Multipliers:
  × proficiency (expert=1.0, advanced=0.85, intermediate=0.65, beginner=0.40)
  × 1.1 if endorsements > 20 (capped at 1.0)
  × 1.05 if duration_months > 24 (capped at 1.0)
  × (assessment_score/100) if skill has assessment

Anti-Stuffing Guard:
  If expert + 0 endorsements + <6 months + no assessment + not in career → ×0.5
```

### Behavioral Signals

The Redrob platform provides rich engagement signals:
- **Openness** (30%): open_to_work_flag, applications submitted, profile completeness
- **Responsiveness** (25%): recruiter_response_rate, avg_response_time_hours
- **Reliability** (20%): interview_completion_rate, offer_acceptance_rate
- **Verification** (15%): verified_email/phone, LinkedIn connected
- **Technical Activity** (10%): github_activity_score

### Honeypot Detection

The challenge dataset contains trap candidates. We detect and penalize:
- **Keyword stuffers**: expert skill claims with zero evidence → ×0.5 multiplier per skill
- **Ghost profiles**: high completeness but inactive >1 year → ×0.85 overall
- **Honeypots**: perfect completeness + near-zero engagement → ×0.80 overall
- **Salary noise**: entry-level exp with senior salary expectations → ×0.85

---

## Output Format

```csv
candidate_id,rank,score,reasoning
CAND_0004989,1,0.9920,"Machine Learning Engineer with 7.0 yrs; 5/5 req skills; response rate 0.76; GitHub 82/100, tier-1 grad."
```

---

## Performance

- **100K candidates**: ~2–3 minutes on a modern laptop CPU
- **Memory**: O(100) — only the top 100 are kept in memory at any time
- **Network**: Zero calls during ranking (LLM is one-time at JD parse, then cached)

---

## File Structure

```
redrob-ranker/
├── rank.py                    # Main entrypoint
├── requirements.txt
├── submission_metadata.yaml
├── README.md
├── src/
│   ├── __init__.py
│   ├── jd_parser.py           # JD parsing (LLM-enhanced, cached)
│   ├── skill_scorer.py        # Skill matching + anti-stuffing
│   ├── title_scorer.py        # Title/career fit
│   ├── experience_scorer.py   # Experience fit
│   ├── education_scorer.py    # Education fit
│   ├── behavioral_scorer.py   # Redrob signals
│   ├── availability_scorer.py # Logistics fit
│   ├── scoring_engine.py      # Composing engine
│   └── utils.py               # JSONL reader, CSV writer, heap utils
├── data/                      # (gitignored for large files)
└── tests/
    ├── test_scoring_engine.py  # Unit tests
    └── sample_test.py          # End-to-end integration test
```

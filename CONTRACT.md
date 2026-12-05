# Interface Contract (`CONTRACT.md`)

All parallel AI agents MUST adhere to these exact JSON schemas and ownership boundaries so independently developed modules plug together cleanly without merge conflicts.

## Strict Privacy Rule (Applies to Every Agent)
- **NEVER** commit real names, personal emails, phone numbers, CVs, personal job histories (`seen_jobs.json`), API keys, Telegram tokens, or Gmail passwords into this repository.
- Any personal rubric, calibration set, or private LoRA adapter MUST remain gitignored locally (`.env.local`, `calibration_gold.json`, `compact_rubric.md`, `private_adapter/`).

---

## 1. Feed Listing Schema (`data/latest_jobs.json`)

Produced by `scrape_feed.py` (Prompt 01), consumed by `training/collect_corpus.py` (Prompt 02) and `local_runner/nightly_local.py` (Prompt 04).

```json
{
  "generated_at": "2026-12-05T04:00:00Z",
  "total_results": 425,
  "sources_health": {
    "ashby:iceye": {"ok": true, "count": 91, "error": null},
    "board:duunitori": {"ok": true, "count": 86, "error": null}
  },
  "results": [
    {
      "title": "Summer Trainee, Strategy",
      "company": "UPM",
      "url": "https://example.com/job/123",
      "location": "Helsinki",
      "posted_date": "2026-12-01",
      "deadline": "2027-02-14",
      "employment_type": "full_time",
      "portal": "jobly",
      "source": "cli",
      "description_snippet": "Optional short preview text (<= 600 chars)"
    }
  ]
}
```

- Missing optional string fields MUST be `null`, never omitted.
- `source` MUST be `"cli"` or `"websearch"`.

---

## 2. Clean Training Corpus Schema (`corpus.jsonl`)

Produced by `training/collect_corpus.py` & `clean_corpus.py` (Prompt 02), consumed by `training/teacher_label_vllm.py` (Prompt 03). One JSON object per line:

```json
{
  "doc_id": "sha256-prefix-16",
  "title": "Analyst Trainee",
  "company": "Example Oy",
  "location": "Helsinki, Finland",
  "language": "fi",
  "portal": "duunitori",
  "url": "https://...",
  "posted_date": "2026-12-01",
  "deadline": "2026-12-20",
  "body_clean": "Plain UTF-8 posting body with HTML/nav/boilerplate stripped (<= 4000 chars)"
}
```

---

## 3. Rubric-Conditioned Scoring Schema (Teacher, MLX Model & `rank_state.py apply`)

Produced by `training/teacher_label_vllm.py` (Prompt 03) and `local_runner/mlx_scorer.py` (Prompt 04), evaluated by `calibration/evaluate_calibration.py` (Prompt 05).

```json
{
  "key": "company_role-slug",
  "status": "scored",
  "scores": {
    "technical": 78,
    "experience": 70,
    "behavioral": 85,
    "career": 92
  },
  "location_verdict": "PASS",
  "language_verdict": "PASS",
  "deadline": "2027-02-14",
  "flags": ["✓ Clean fit", "⚠ Tech: SQL nice-to-have"],
  "strengths": [
    "Matches corporate strategy track in Helsinki",
    "Student-friendly summer trainee scope"
  ],
  "gaps": [
    "Prefers 2nd-3rd year studies; highlight analytical project evidence"
  ],
  "digest": "Summer 2027 Corporate Strategy trainee in Helsinki focusing on market analysis, financial modeling, and executive slides. Requires strong Excel, English/Finnish, and analytical background.",
  "guard": "clean"
}
```

### Weighted Overall Score Formula (must match `ai-job-search/tools/rank_state.py`)
```text
overall = 0.30 * technical + 0.25 * experience + 0.15 * behavioral + 0.30 * career
```
- `status`: `"scored" | "expired" | "unreachable"`
- `location_verdict` / `language_verdict`: `"PASS" | "FAIL" | "FLAG"`
- `flags`: Inline UI/Telegram tags (`"✓ Clean fit"`, `"⚠ Tech: ..."`, `"⚠ 3rd+ yr"`, `"⚠ Master's"`, `"⚠ Exp: ..."`, `"⚠ Full-time perm"`).
- Telegram morning ping threshold: `overall >= 55` (and `location_verdict != "FAIL"` and `language_verdict != "FAIL"`), plus any open match with `deadline <= 5 days`.

---

## 4. Local Calibration Gold Set Schema (`calibration_gold.json`, strictly gitignored)

Produced by `calibration/rate_cli.py` and consumed by `calibration/evaluate_calibration.py` & `calibration/train_local_adapter.py` (Prompt 05):

```json
{
  "jobs": [
    {
      "id": 1,
      "title": "...",
      "company": "...",
      "location": "...",
      "portal": "...",
      "url": "https://...",
      "body_clean": "...",
      "user_rating": "Dream",
      "user_score_anchor": 90,
      "user_reason": "Why the candidate rated this posting this way"
    }
  ]
}
```

Rating anchors: `Dream` (`90`), `Strong` (`78`), `Stretch` (`62`), `Skip` (`25`).

---

## 5. Git Branch / Coordination Rules for Parallel Agents
- Each agent works ONLY inside its assigned owned paths from `ARCHITECTURE.md` (use a dedicated branch `feat/<workstream>` if multiple agents commit simultaneously).
- Never modify `CONTRACT.md` without coordinating with the repo owner.
- Every workstream MUST ship runnable tests (`uv run pytest` or explicit smoke command) before marking done.

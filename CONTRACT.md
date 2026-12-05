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
      "description_snippet": "Optional short preview text (<= 600 chars)",
      "first_seen_in_feed": "2026-12-05",
      "days_open": 1,
      "repost_count": 0
    }
  ]
}
```

- Missing optional string fields MUST be `null`, never omitted.
- `source` MUST be `"cli"` or `"websearch"`.
- `first_seen_in_feed`, `days_open`, and `repost_count` are optional longitudinal fields maintained across daily runs in `data/history_index.json` to power objective ghost/shadow-job detection.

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
  "interest_iem": 92,
  "requirements_match": 84,
  "scores": {
    "technical": 82,
    "experience": 86,
    "behavioral": 90,
    "career": 94
  },
  "location_verdict": "PASS",
  "language_verdict": "PASS",
  "schedule_verdict": "PASS",
  "ghost_risk": "low",
  "ghost_signals": [],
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

### Dual-Meter, Ghost-Job Risk & Weighted Overall Score Formula (compatible with `ai-job-search/tools/rank_state.py`)
Every posting is surfaced to the user on **two explicit meters (`0–100`)** plus a **ghost/shadow-job risk indicator**:
- **`interest_iem`** (`0–100`): How interesting and relevant the role is to the candidate's IEM / business / leadership / target tracks.
- **`requirements_match`** (`0–100`): How realistically the candidate's current study stage, skills, and experience match what the employer is hiring for.
- **`ghost_risk`** (`"low" | "medium" | "high"`) + **`ghost_signals`** (short factual reasons): Combines longitudinal feed metadata (`days_open > 45`, `repost_count >= 2`) with textual cues (evergreen *"open application / talent pool / tulevia tarpeita varten"*, missing team/contact/start-date/deadline, contradictory requirements, unnamed staffing-agency fishing). Never hard-deletes a job—advises the candidate so they don't waste time on dead/evergreen listings.

For compatibility with `rank_state.py`, the 4 sub-scores remain present and determine `overall`:
```text
overall = 0.30 * technical + 0.25 * experience + 0.15 * behavioral + 0.30 * career
```
(If a downstream tool needs to derive the two meters from legacy 4-axis scores: `interest_iem ≈ 0.67 * career + 0.33 * behavioral`, `requirements_match ≈ 0.55 * technical + 0.45 * experience`.)
- `status`: `"scored" | "expired" | "unreachable"`
- `location_verdict` / `language_verdict` / `schedule_verdict`: `"PASS" | "FAIL" | "FLAG"`
- `flags`: Inline UI/Telegram tags (`"✓ Clean fit"`, `"⚠ Tech: ..."`, `"⚠ 3rd+ yr"`, `"⚠ Master's"`, `"⚠ Exp: ..."`, `"⚠ Full-time perm"`, `"⚠ Ghost risk: high"`).
- Telegram morning ping threshold (wide-open policy): **`(overall >= 55 OR requirements_match >= 75)`** (and no `"FAIL"` gate), displaying both meters (`[IEM 92 | Req 84]`) plus any `medium`/`high` ghost-risk warning, and any open match with `deadline <= 5 days`.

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
      "user_interest_iem": 92,
      "user_requirements_match": 85,
      "user_score_anchor": 90,
      "user_reason": "Why the candidate rated this posting this way"
    }
  ]
}
```

Rating anchors: `Dream` (`90`), `Strong` (`78`), `Stretch` (`62`), `Skip` (`25`), optionally paired with separate `user_interest_iem` (`0–100`) and `user_requirements_match` (`0–100`) ratings.

---

## 5. Git Branch / Coordination Rules for Parallel Agents
- Each agent works ONLY inside its assigned owned paths from `ARCHITECTURE.md` (use a dedicated branch `feat/<workstream>` if multiple agents commit simultaneously).
- Never modify `CONTRACT.md` without coordinating with the repo owner.
- Every workstream MUST ship runnable tests (`uv run pytest` or explicit smoke command) before marking done.

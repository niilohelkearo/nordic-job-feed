# Integrating `nordic-job-feed` with `ai-job-search`

This guide connects the public, zero-personal-data `nordic-job-feed` pipeline into a private local [`ai-job-search`](https://github.com/ai-job-search-dev/ai-job-search) workspace.

---

## 1. Privacy Boundary (Check First)
- Keep `nordic-job-feed` **public & zero-PII** (scrapers, training code, synthetic profiles, benchmark).
- Keep your `ai-job-search` checkout **strictly local** (or pushed only to a **private** `origin` repo — never to a public fork).
- Verify your `ai-job-search/.gitignore` ignores:
  - `.env.local`
  - `**/job_scraper/seen_jobs.json`
  - `**/job_scraper/cache/`
  - `**/job_scraper/calibration_*.json`
  - `**/job_scraper/*.md`
  - `models/`

---

## 2. Sync Local Runner & Calibration Scripts
Copy the local runner and calibration tools into `ai-job-search/tools/`:
- `local_runner/nightly_local.py` → `tools/nightly_local.py`
- `local_runner/prefilter.py` → `tools/prefilter.py`
- `local_runner/linkedin_alerts.py` → `tools/linkedin_alerts.py`
- `local_runner/telegram_digest.py` → `tools/telegram_digest.py`
- `local_runner/mlx_scorer.py` → `tools/mlx_scorer.py`
- `calibration/*.py` → `tools/`

Create `.env.local` from `local_runner/.env.example` and `job_scraper/compact_rubric.md` from `local_runner/CANDIDATE_RUBRIC.example.md`.

---

## 3. How the Pieces Wire Together
1. `nightly_local.py` pulls `https://raw.githubusercontent.com/<user>/nordic-job-feed/main/data/latest_jobs.json` (plus optional LinkedIn Job Alert IMAP emails via `linkedin_alerts.py --imap` upgraded to direct ATS URLs via `resolve_canonical_urls()`).
2. `tools/scrape_state.py store` deduplicates against `job_scraper/seen_jobs.json`.
3. `tools/rank_state.py sweep --write` expires past-deadline postings for 0 tokens.
4. New postings are fetched with `tools/fetch_page.py`, sanitized with `tools/posting_guard.py`, and cached to `job_scraper/cache/<key>.txt`.
5. `tools/prefilter.py` drops senior/exec, pure-Swedish, and specialized building-CAD postings.
6. `tools/mlx_scorer.py` evaluates surviving jobs on Apple Silicon (`[IEM X | Req Y]` + `ghost_risk`) and writes back via `tools/rank_state.py apply`.
7. `tools/html_report.py` refreshes the offline dashboard and `tools/telegram_digest.py` pings Telegram for `(overall >= 55 OR requirements_match >= 75)` and `<= 5-day` deadlines.
8. `tools/prepare_apply_context.py` reuses `job_scraper/cache/<key>.txt` so `/apply` skips redundant fetches and unused LaTeX template docs.

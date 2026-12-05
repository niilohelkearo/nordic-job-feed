# Prompt 01 — Expand & Harden Deterministic Nordic Job Scrapers

Read `ARCHITECTURE.md` and `CONTRACT.md` first.

## Your Scope & Ownership
- **You own:** `scrapers/`, `scrape_feed.py`, `tests/test_scrapers.py`, and `workflows/nightly-scrape.yml.template`.
- **Do NOT touch:** `training/`, `local_runner/`, `calibration/`, `weekend_sweep/`, `docs/`, or `CONTRACT.md`.
- **Privacy rule:** Zero personal data anywhere in code, tests, or output.

## Goal
Expand our deterministic, zero-LLM-token Finnish & Nordic job scraper suite from the current 14 sources (~425 live jobs) to **25+ verified, rock-solid sources** with full `robots.txt` compliance, polite retry/backoff, and unit tests.

## Required Tasks
1. **Verify and expand direct public ATS feeds (`scrapers/ats.py`):**
   - Keep every currently working ATS feed (`ICEYE` Ashby; `Wolt`, `Oura`, `Smartly` Greenhouse; `Mandatum`, `Futurice`, `Columbia Road` Teamtailor; `UPM`, `KONE` Workday). Remove or fix `teamtailor:swappie` if it returns 0 jobs.
   - Discover and **live-verify** (`HTTP 200` + real parsed jobs!) at least **10–15 additional Nordic/Finnish target employers** across Ashby, Greenhouse, Teamtailor RSS, Jobylon JSON/RSS, Lever, or Workday (e.g., `Gofore`, `Reaktor`, `Vincit`, `Nitor`, `Nordic Healthcare Group`, `Nokia`, `Neste`, `Nordea`, `OP`, `Ilmarinen`, `Varma`, `Supermetrics`, `Aiven`, `IQM`, `Supercell`, `Wärtsilä`, `Fortum`, `Metso`, `ABB Finland`, `Valmet`).
   - Only commit slugs that are **live-verified** during your run.
2. **Harden core Finnish job boards (`scrapers/finnish_boards.py`):**
   - Improve `duunitori`, `jobly`, `thehub`, and `academicwork` parsers to reliably extract `posted_date` (ISO `YYYY-MM-DD` where available), `deadline` (ISO `YYYY-MM-DD` where available), `company`, and clean `location`.
   - Investigate whether `atalent.fi` or `tyopaikat.oikotie.fi` expose a clean public JSON/Sanity/RSS API that works without headless browsers or CAPTCHA/WAF bypasses; add them ONLY if they work cleanly and respect `robots.txt`.
3. **Add longitudinal ghost-job tracking (`data/history_index.json`) + `robots.txt` retry/backoff (`scrapers/models.py`, `scrape_feed.py`):**
   - Maintain a compact `data/history_index.json` keyed by normalized `(company, title)` + URL tracking `first_seen_in_feed`, `last_seen_in_feed`, `days_open`, and `repost_count` (increments when a listing disappears for >= 3 days and reappears), and attach those 3 fields to every item in `data/latest_jobs.json` (`CONTRACT.md` §1) so downstream ghost/shadow-job scoring has objective longitudinal data.
   - Add exponential backoff on HTTP 429/5xx (max 3 attempts), per-host concurrency throttling, and optional `robots.txt` checking before scraping HTML pages.
   - Never bypass CAPTCHAs, login walls, or `robots.txt` disallow rules.
4. **Tests (`tests/test_scrapers.py`):**
   - Add offline fixture-based `pytest` unit tests validating the exact `CONTRACT.md` §1 schema (`title`, `company`, `url`, `location`, `posted_date`, `deadline`, `employment_type`, `portal`, `source`, `description_snippet`) across all ATS and board parsers.
   - Add `pytest` to `[dependency-groups] dev` in `pyproject.toml`.

## Done Criteria
- `uv run pytest tests/test_scrapers.py` passes 100%.
- `uv run python scrape_feed.py` runs end-to-end with zero failed sources, prints healthy counts across 20+ verified sources, and writes a valid `data/latest_jobs.json` conforming strictly to `CONTRACT.md` §1.

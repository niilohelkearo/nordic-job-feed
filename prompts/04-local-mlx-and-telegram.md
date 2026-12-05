# Prompt 04 — Harden Local Apple M4 MLX Runner, LinkedIn Alerts & Telegram Digest

Read `ARCHITECTURE.md` and `CONTRACT.md` first.

## Your Scope & Ownership
- **You own:** `local_runner/` (`prefilter.py`, `linkedin_alerts.py`, `telegram_digest.py`, `mlx_scorer.py`, `nightly_local.py`, `launchd/`, `CANDIDATE_RUBRIC.example.md`, `.env.example`, `README.md`) and `tests/test_local_runner.py`.
- **Do NOT touch:** `scrapers/`, `training/`, `calibration/`, `weekend_sweep/`, `docs/`, or `CONTRACT.md`.
- **Privacy rule:** Zero personal names, emails, paths (`/Users/...`), tokens, or private data in any committed file.

## Goal
Turn the starter templates in `local_runner/` into a bulletproof, well-tested, zero-API-token daily runner for **macOS Apple Silicon (M4, 16 GB RAM)** that wakes every morning, pulls `latest_jobs.json` + official LinkedIn Job Alert emails, deduplicates, pre-filters, scores locally via Apple MLX, and sends a clean private Telegram digest.

## Required Tasks
1. **Harden `local_runner/prefilter.py`:**
   - Ensure early-career rescue rules never drop `Founder's Associate`, `Junior Analyst`, `Kesätyö`, `Trainee`, `Intern`, or `Part-time` roles, while accurately dropping obvious `Senior / Staff / Principal / Director / VP / Head of / 6+ years` and pure-Swedish postings.
   - Add Finnish/English location sanity helper (keeps Tampere, Espoo, Helsinki, Capital Region, Finland, Remote/EU; flags or drops unrelated foreign onsite-only cities).
2. **Harden `local_runner/linkedin_alerts.py`:**
   - Parse real-world LinkedIn Job Alert HTML and plain-text emails cleanly (handling tracking redirect URLs, quoted-printable encoding, multiple jobs per digest email, and deduplicating by LinkedIn job ID).
   - Add an optional canonical-URL resolver helper (`--resolve-employer`) that matches `(company, title)` against `latest_jobs.json` first so LinkedIn alert items reuse the richer ATS/board URL whenever available.
3. **Harden `local_runner/mlx_scorer.py`:**
   - Strictly validate every model response against `CONTRACT.md` §3 (recompute `overall = 0.30*technical + 0.25*experience + 0.15*behavioral + 0.30*career`, clamp `0..100`, retry once with lower temperature if JSON parsing fails).
   - Log Apple M4 throughput stats (`jobs/sec`, `tokens/sec`, peak RAM) and support both base MLX model (`--model`) and optional local private LoRA adapter (`--adapter`).
4. **Harden `local_runner/telegram_digest.py` & `nightly_local.py`:**
   - Implement the wide-open Telegram pass rule: ping when **`(overall >= 55 OR requirements_match >= 75)`** (and no `"FAIL"` gate), grouping matches into **High Priority (`overall >= 70`)** vs. **Options / Stretch** while displaying `[IEM X | Req Y]` and surfacing any `medium`/`high` `ghost_risk` badge (`⚠ Ghost: high (...)`), plus **Urgent Deadlines (`<= 5 days`)** at the top and **Scraper Health Alerts**.
   - Handle Telegram 4096-character limit cleanly by splitting into multiple messages if needed rather than truncating mid-tag.
   - Add `local_runner/README.md` with step-by-step macOS setup (Telegram `@BotFather`, Gmail App Password for read-only IMAP, installing `mlx-lm`, and installing the `launchd` plist).
5. **Comprehensive Tests (`tests/test_local_runner.py`):**
   - Unit tests for `prefilter.py` (FI/EN/SV edge cases, rescue rules), `linkedin_alerts.py` (sample HTML & plain-text alert emails), `telegram_digest.py` (HTML escaping, urgent deadlines, score thresholds, message splitting), and `mlx_scorer.py` JSON validation/scoring math (mocked model output).

## Done Criteria
- `uv run pytest tests/test_local_runner.py` passes 100%.
- `local_runner/telegram_digest.py --dry-run` works cleanly on fixture data.

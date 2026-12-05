# Prompt 06 — Weekend Firecrawl Sweep, `ai-job-search` Integration & `/apply` Token-Diet Docs

Read `ARCHITECTURE.md` and `CONTRACT.md` first.

## Your Scope & Ownership
- **You own:** `weekend_sweep/` (`weekend_firecrawl_sweep.py`, `README.md`), `docs/` (`INTEGRATION_AI_JOB_SEARCH.md`, `APPLY_TOKEN_DIET.md`, `BENCHMARK_TEMPLATE.md`), `README.md` (root), and `tests/test_weekend_sweep.py`.
- **Do NOT touch:** `scrapers/`, `training/`, `local_runner/`, `calibration/`, or `CONTRACT.md`.
- **Privacy rule:** Zero personal info, real names, CVs, or credentials.

## Goal
Complete the weekend sweep tooling for niche consulting & indexed LinkedIn roles, write clean integration docs connecting `nordic-job-feed` into `ai-job-search`, and document the `/apply` token-diet pattern (~50% fewer tokens per application) plus a CV-ready project `README.md`.

## Required Tasks
1. **Harden `weekend_sweep/weekend_firecrawl_sweep.py`:**
   - Support loading query sets from a clean `weekend_sweep/queries.json` config file (so users can add/edit target consulting boutiques or LinkedIn search queries without editing Python).
   - Add deduplication by canonical URL, support `--out <file>` standalone mode (without requiring `ai-job-search` installed), and graceful `--dry-run` mode printing exact `firecrawl search` commands.
   - Add unit tests in `tests/test_weekend_sweep.py` mocking `firecrawl` subprocess output.
2. **Write `docs/INTEGRATION_AI_JOB_SEARCH.md`:**
   - Step-by-step guide wiring `nordic-job-feed` + `local_runner/` into an existing `ai-job-search` checkout (`tools/scrape_state.py`, `tools/rank_state.py`, `tools/posting_guard.py`, `tools/html_report.py`), including privacy checklist (`git status` / `.gitignore` verification).
3. **Write `docs/APPLY_TOKEN_DIET.md`:**
   - Concrete checklist and diff guide for cutting `/apply` frontier-LLM token usage by ~50%:
     1. Reading pre-fetched, `posting_guard`-sanitized job text from `job_scraper/cache/<key>.txt` before hitting the web again.
     2. Trimming unused LaTeX / multi-OS boilerplate from CV template docs when using an HTML→PDF 1-page template.
     3. Passing the local MLX model's 120-token structured digest + compact gap flags into `/apply` triage.
4. **Write `docs/BENCHMARK_TEMPLATE.md` & Polish Root `README.md`:**
   - Create a crisp, portfolio-grade root `README.md` with architecture diagram, quickstart, multi-agent `prompts/` table, privacy guarantees, and a clean placeholder table for the Phase 2 Verda H100 distillation benchmark (`70B Teacher` vs. `Untuned Base` vs. `Distilled 4B/7B MLX` on Apple M4).

## Done Criteria
- `uv run pytest tests/test_weekend_sweep.py` passes 100%.
- Root `README.md` and all `docs/*.md` links resolve cleanly with zero personal data.

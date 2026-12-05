# `/apply` Token Diet — Cutting Application Token Cost by ~50%

By default, running `/apply <url>` in an `ai-job-search` workspace re-fetches and re-parses the full webpage (~2,500–5,000 tokens) and loads large multi-template documentation (`apply.md` + `05-cv-templates.md` with ~400 lines of LaTeX boilerplate + `06-cover-letter-templates.md` + `04-job-evaluation.md`).

## Three-Part Token Diet (Zero Upstream Merge Conflicts)

Instead of deleting sections from upstream `.claude/` docs (which breaks upstream `pytest` regression assertions), use a **lightweight context bundler** (`tools/prepare_apply_context.py`) alongside the morning cache:

1. **Reuse Cached, Pre-Sanitized Posting Text (`job_scraper/cache/<key>.txt`):**
   - `nightly_local.py` already fetches new postings via `tools/fetch_page.py` and sanitizes them via `tools/posting_guard.py`.
   - `/apply` reads `job_scraper/cache/<key>.txt` directly, saving both a web-fetch subagent turn and HTML boilerplate tokens.
2. **Load Only the Active HTML Template Manifest:**
   - When an HTML→PDF template (e.g., `nordic-cv-1page` / `nordic-cover-1page`) is active, bundle only `templates/cv/<name>/TEMPLATE.md` + `templates/cover_letters/<name>/TEMPLATE.md` instead of the ~400-line LaTeX `moderncv` guide.
3. **Pass the Local MLX Digest + Dual-Meter Metadata:**
   - Include the stored `interest_iem`, `requirements_match`, `ghost_risk`, `flags`, and 120-token `digest` from `seen_jobs.json` so the frontier writer immediately knows which gap to address and which strengths to lead with.

## Estimated Savings per `/apply` Run

| Context Component | Stock `/apply` | With Token Diet |
|---|---:|---:|
| Posting fetch + HTML noise | ~4,000 tokens (+ subagent turn) | **~800–1,200 tokens** (cached clean text) |
| CV & cover template instructions | ~12,000 tokens (LaTeX + HTML) | **~2,000 tokens** (active HTML `TEMPLATE.md` only) |
| Company research (if cached) | ~3,000 tokens | **~600 tokens** (`company_research/<slug>.json`) |
| **Total per application** | **~19,000+ tokens + subagent** | **~3,500–4,500 tokens (single pass)** |

# nordic-job-feed

Zero-cloud-token overnight Finnish & Nordic job discovery, Verda H100 model distillation (70B → 4-bit Apple Silicon MLX), interactive personal rating calibration, and private morning Telegram digests.

## Key Docs
- **[`ARCHITECTURE.md`](ARCHITECTURE.md)** — Full system design, privacy boundaries, Boat + Verda one-time compute budget, and parallel workstream ownership map.
- **[`CONTRACT.md`](CONTRACT.md)** — Exact JSON schemas (`latest_jobs.json`, `corpus.jsonl`, scoring output, `calibration_gold.json`) so parallel AI agents integrate without conflicts.
- **[`prompts/README.md`](prompts/README.md)** — **6 self-contained, copy-paste-ready prompts** with disjoint file ownership so multiple AI coding agents (Claude Code, Codex, Gemini, Boat VMs, Verda GPU nodes) can build this project simultaneously.

## Quick Start (Phase 1 Scrapers — Working Live Today)

```bash
uv sync
uv run python scrape_feed.py
```

Writes normalized public Nordic job listings to `data/latest_jobs.json` (400+ live jobs in ~3 seconds across Ashby, Greenhouse, Teamtailor RSS, Workday JSON, Duunitori, Jobly, The Hub, and Academic Work — zero LLM tokens, zero personal data).

## Privacy Guarantee
- **Public repo / GitHub Actions / Hugging Face weights:** Strictly public job listings + synthetic early-career profiles only.
- **100% local on Apple Silicon (gitignored):** Candidate profile (`compact_rubric.md`), `seen_jobs.json`, personal ratings (`calibration_gold.json`), optional private M4 LoRA adapter, Gmail IMAP LinkedIn alert credentials, and Telegram bot tokens.

## Enable 06:00 GitHub Actions Cron
Copy `workflows/nightly-scrape.yml.template` to `.github/workflows/nightly-scrape.yml` in the GitHub UI (or run `gh auth refresh -s workflow` first to push workflows from CLI).

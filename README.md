# nordic-job-feed

Zero-cloud-token overnight Finnish & Nordic job discovery, **Verda H100 → Apple Silicon MLX** dual-meter model distillation, interactive personal rating calibration, and private morning Telegram digests.

```text
06:00 EET (GitHub Actions, €0/mo, zero PII)
  38 verified ATS & Finnish board sources ──► data/latest_jobs.json + history_index.json
                                                    │
07:00 / Mac Wake (Apple M4 16 GB, 0 API tokens)     ▼
  LinkedIn Alerts + prefilter.py + posting_guard ──► 4-bit MLX Scorer ([IEM X | Req Y] + Ghost Risk)
                                                    │
                                                    ▼
  Telegram Morning Digest (overall >= 55 OR req >= 75) + cached clean text for /apply
```

## Key Features
- **38 Live Verified Sources (~750 jobs in ~3s):** Ashby (`ICEYE`, `Reaktor`, `Supercell`, `Hoxhunt`), Greenhouse (`Wolt`, `Oura`, `Smartly`, `Solita`, `RELEX`, `Housemarque`), Teamtailor RSS (`Mandatum`, `Futurice`, `Columbia Road`, `Eficode`, `Granlund`, `IQM`, `Sitowise`, `Siili`, `Fingrid`, `Huawei`), Workday JSON (`UPM`, `KONE`), Lever (`Netlight`), SmartRecruiters (`AFRY`, `Konecranes`), SAP SuccessFactors (`Neste`, `Kemira`, `Wärtsilä`, `Fortum`, `Outokumpu`, `Nordea`, `Hiab`, `Vaisala`), plus `Jobly`, `The Hub`, `Academic Work`, and `aTalent`.
- **Robots.txt-Compliant & Polite:** RFC 9309 `robots.txt` enforcement, exponential backoff, per-host concurrency caps; `duunitori.fi` (`Disallow: /`) is automatically skipped in `scrape_feed.py` and recovered cleanly via search-index hits in `weekend_sweep/weekend_firecrawl_sweep.py --only duunitori`.
- **Dual-Meter + Longitudinal Ghost-Job Detection:** Scores every job on **`interest_iem` (0–100)** and **`requirements_match` (0–100)**, tracks `first_seen_in_feed`, `days_open`, and `repost_count` in `data/history_index.json`, and flags evergreen/ghost listings (`ghost_risk: low|medium|high`).
- **Phase 2.5 Interactive Calibration (`calibration/`):** Rate real postings on both meters + `"Why?"`, measure Spearman ρ and false-negative rate, and optionally train a private ~20 MB M4 MLX LoRA adapter locally.

## Repository Map
- **[`ARCHITECTURE.md`](ARCHITECTURE.md)** & **[`CONTRACT.md`](CONTRACT.md)** — End-to-end architecture, privacy boundary, and JSON contracts.
- **[`prompts/`](prompts/README.md)** — Disjoint multi-agent build prompts (`01`–`06`).
- **[`training/`](training/README.md)** — Sharded Boat corpus collector (`collect_corpus.py`, `clean_corpus.py`) + Verda H100 70B→7B/4B LoRA distillation, zero-leakage holdout benchmark, and 4-bit Apple MLX export.
- **[`local_runner/`](local_runner/README.md)** — Apple M4 morning runner, LinkedIn Job Alert IMAP parser, pre-filter, MLX scorer, Telegram digest, and `launchd` plist.
- **[`calibration/`](calibration/README.md)** — Interactive dual-meter rating CLI, evaluator, and private local M4 LoRA trainer.
- **[`weekend_sweep/`](weekend_sweep/README.md)** — Configurable `firecrawl search` sweep (`queries.json`, `--dry-run`).
- **[`docs/`](docs/INTEGRATION_AI_JOB_SEARCH.md)** — [`INTEGRATION_AI_JOB_SEARCH.md`](docs/INTEGRATION_AI_JOB_SEARCH.md), [`APPLY_TOKEN_DIET.md`](docs/APPLY_TOKEN_DIET.md), [`BENCHMARK_TEMPLATE.md`](docs/BENCHMARK_TEMPLATE.md), and **[`PROJECT_STATUS.md`](docs/PROJECT_STATUS.md)** (current status, verified source findings, decisions, Verda budget, next steps).

## Quick Start

```bash
uv sync
uv run pytest -v
uv run python scrape_feed.py
```

## Enable 06:00 GitHub Actions Cron
Copy `workflows/nightly-scrape.yml.template` to `.github/workflows/nightly-scrape.yml` in the GitHub web UI (or run `gh auth refresh -s workflow` first to push workflows from CLI).

## Privacy Guarantee
- **Public repo / GitHub Actions / Hugging Face weights:** Strictly public job listings + synthetic early-career profiles only.
- **100% local & gitignored:** `compact_rubric.md`, `seen_jobs.json`, `calibration_gold.json`, `private_adapter/`, `.env.local`, Gmail IMAP credentials, and Telegram bot tokens.

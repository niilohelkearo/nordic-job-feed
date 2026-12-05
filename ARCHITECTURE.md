# Nordic Job Feed & Local MLX Scorer — Architecture

An open-source, zero-cloud-token daily job discovery and scoring pipeline for Finnish & Nordic early-career, trainee, analyst, startup, and industrial engineering roles.

## Design Goals

1. **Zero ongoing cloud compute or LLM API cost:** Daily scraping runs on free GitHub Actions (`06:00 EET`); daily ranking runs locally on Apple Silicon (M4 16 GB) using a 4-bit distilled 4B–7B Apple MLX model (~15–20s per morning batch).
2. **Strict privacy boundary:** Zero personal data (CVs, profiles, email credentials, Telegram tokens, or personal ratings) ever enters this repository, GitHub Actions, or the public Hugging Face model weights.
3. **Rubric-conditioned generalization:** The Verda-distilled 4B–7B model takes `[job posting] + [candidate rubric text]` dynamically at runtime so it never goes stale as a candidate's CV evolves, and can be published openly on Hugging Face.
4. **Personal precision via local calibration:** An interactive local rating loop ("Gold Calibration Set") tunes a compact ~500-token runtime rubric and optionally trains a tiny (~20 MB) private local MLX LoRA adapter strictly on-device.

---

## End-to-End Flow

```text
PUBLIC / CLOUD (€0/mo forever — ZERO personal data)
┌──────────────────────────────────────────────────────────────────────┐
│ GitHub Actions (06:00 EET daily, public repo: nordic-job-feed)       │
│  • Scrapes Core Finnish boards (Duunitori, Jobly, The Hub,           │
│    Academic Work, etc.) + ~25 company ATS APIs (Ashby, Greenhouse,   │
│    Teamtailor RSS, Workday JSON, Jobylon)                            │
│  • Commits normalized data/latest_jobs.json + per-source health      │
│  (+ Optional weekend Firecrawl sweep for niche consulting & LinkedIn)│
└───────────────────────────────┬──────────────────────────────────────┘
                                │ HTTPS fetch on Mac morning wake
                                ▼
LOCAL ON APPLE SILICON (M4 16 GB) — 100% PRIVATE
┌──────────────────────────────────────────────────────────────────────┐
│ macOS launchd (07:00 daily or immediately on morning wake)           │
│  1. Fetch latest_jobs.json + parse official LinkedIn Job Alert emails│
│  2. Deduplicate against local seen_jobs.json + auto-expire deadlines │
│  3. Fetch ONLY new ads → sanitize via posting_guard → cache text     │
│  4. Deterministic pre-filter (drops senior/exec & pure-Swedish ads)  │
│  5. Local 4B–7B Apple MLX scorer (~15–20s on M4 GPU)                 │
│     • Uses local compact_rubric.md + optional private M4 LoRA adapter│
│  6. Update local state + refresh offline HTML dashboard              │
│  7. Send private Telegram Bot digest (score >= 55 + <=5d deadlines)  │
└──────────────────────────────────────────────────────────────────────┘
```

---

## One-Time Hackathon Compute Budget (Boat + Verda)

| Stage | Platform | Est. Budget | Permanent Output (€0/mo after) |
|---|---|---|---|
| Parallel corpus crawl (5k–8k public Nordic job ads) | **Boat** (forked CPU VMs, zero egress) | ~€15–€25 | Clean sharded `corpus.jsonl` |
| 70B teacher labeling (25 synthetic profiles × postings) | **Verda** (H100 `vLLM`) | ~€30–€50 | `train.jsonl` + `eval_holdout.jsonl` |
| LoRA fine-tuning (4B–7B base) + eval + 4-bit MLX export | **Verda** (H100) | ~€30–€50 | Public Hugging Face 4-bit MLX model + benchmark card |
| Daily operations forever | **GitHub Actions + Local Apple M4** | **€0/mo** | Morning Telegram digest + cached clean postings |

---

## Parallel Multi-Agent Workstream Ownership

To let multiple AI coding agents work simultaneously without merge conflicts, each prompt in [`prompts/`](prompts/) owns disjoint paths (see [`CONTRACT.md`](CONTRACT.md) for shared schemas):

| Prompt | Workstream | Owned Paths |
|---|---|---|
| [`prompts/01-expand-nordic-scrapers.md`](prompts/01-expand-nordic-scrapers.md) | Expand ATS + Finnish board scrapers & tests | `scrapers/`, `scrape_feed.py`, `tests/test_scrapers.py` |
| [`prompts/02-boat-corpus-collector.md`](prompts/02-boat-corpus-collector.md) | Boat parallel corpus crawler & cleaner | `training/collect_corpus.py`, `training/clean_corpus.py`, `training/README.md` |
| [`prompts/03-verda-distillation-pipeline.md`](prompts/03-verda-distillation-pipeline.md) | Verda H100 synthetic profiles, 70B labeling, LoRA, MLX export, benchmark | `training/synthetic_profiles.py`, `training/teacher_label_vllm.py`, `training/train_lora.py`, `training/export_mlx.py`, `training/eval_benchmark.py` |
| [`prompts/04-local-mlx-and-telegram.md`](prompts/04-local-mlx-and-telegram.md) | Harden local M4 MLX runner, LinkedIn IMAP parser, Telegram, `launchd` | `local_runner/`, `tests/test_local_runner.py` |
| [`prompts/05-calibration-and-personal-lora.md`](prompts/05-calibration-and-personal-lora.md) | Interactive rating CLI, precision evaluator & private M4 LoRA adapter | `calibration/`, `tests/test_calibration.py` |
| [`prompts/06-apply-token-diet-and-docs.md`](prompts/06-apply-token-diet-and-docs.md) | Weekend Firecrawl sweep, `ai-job-search` integration & `/apply` token-diet docs | `weekend_sweep/`, `docs/` |

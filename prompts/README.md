# Parallel AI Agent Prompts

Each prompt file in this directory is **self-contained** and owns a **disjoint set of files** so you can launch 2 to 6 AI coding agents simultaneously (Claude Code, Codex, Gemini, Boat VMs, Verda GPU nodes) without merge conflicts.

## How to Run in Parallel

1. Clone this repository into each agent's workspace (or create a separate git branch `feat/<name>` per agent).
2. Copy-paste the contents of one prompt file into each AI agent.
3. Have each agent read [`../ARCHITECTURE.md`](../ARCHITECTURE.md) and [`../CONTRACT.md`](../CONTRACT.md) first — every prompt enforces the exact shared JSON schemas.

| # | Prompt File | Best Environment | Owned Paths |
|---|---|---|---|
| **01** | [`01-expand-nordic-scrapers.md`](01-expand-nordic-scrapers.md) | Local / Boat / Any AI | `scrapers/`, `scrape_feed.py`, `tests/test_scrapers.py` |
| **02** | [`02-boat-corpus-collector.md`](02-boat-corpus-collector.md) | Boat CPU VM Fleet | `training/collect_corpus.py`, `training/clean_corpus.py`, `training/README.md` |
| **03** | [`03-verda-distillation-pipeline.md`](03-verda-distillation-pipeline.md) | Verda H100 GPU Node | `training/synthetic_profiles.py`, `training/teacher_label_vllm.py`, `training/train_lora.py`, `training/export_mlx.py`, `training/eval_benchmark.py` |
| **04** | [`04-local-mlx-and-telegram.md`](04-local-mlx-and-telegram.md) | Local Apple M4 / Any AI | `local_runner/`, `tests/test_local_runner.py` |
| **05** | [`05-calibration-and-personal-lora.md`](05-calibration-and-personal-lora.md) | Local Apple M4 / Any AI | `calibration/`, `tests/test_calibration.py` |
| **06** | [`06-apply-token-diet-and-docs.md`](06-apply-token-diet-and-docs.md) | Local / Any AI | `weekend_sweep/`, `docs/`, `README.md` |

### Recommended Execution Order
- **Wave 1 (Run all 4 simultaneously right now):** Prompts **01**, **04**, **05**, and **06** have zero dependencies on each other.
- **Wave 2 (Run on Boat + Verda before hackathon credits expire):** Prompt **02** (Boat parallel crawl → `corpus.jsonl`) feeds directly into Prompt **03** (Verda H100 70B teacher labeling → LoRA fine-tuning → 4-bit Apple MLX export).

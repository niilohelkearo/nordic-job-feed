# Prompt 05 — Interactive Calibration CLI, Precision Evaluator & Private M4 LoRA Adapter

Read `ARCHITECTURE.md` and `CONTRACT.md` first.

## Your Scope & Ownership
- **You own:** `calibration/` (`rate_cli.py`, `evaluate_calibration.py`, `train_local_adapter.py`, `README.md`) and `tests/test_calibration.py`.
- **Do NOT touch:** `scrapers/`, `training/`, `local_runner/`, `weekend_sweep/`, `docs/`, or `CONTRACT.md`.
- **Privacy rule:** All personal ratings (`calibration_gold.json`) and private LoRA adapters (`private_adapter/`) are strictly local and gitignored. Never commit personal ratings or CV text.

## Goal
Build the **Phase 2.5 Personal Calibration Toolkit** that lets a user interactively rate 30–50 real job postings (with 1-line "why" explanations), empirically measure how accurately the local MLX model matches *their* real judgment, extract boundary examples for `compact_rubric.md`, and optionally fine-tune a tiny **~20 MB private Apple MLX LoRA adapter** directly on their Mac M4 in ~5 minutes.

## Required Tasks
1. **Interactive Terminal Rating Tool (`calibration/rate_cli.py`):**
   - Loads a pool of real postings (`--pool calibration_pool.json` or directly from `data/latest_jobs.json`), displays 1 posting at a time (title, company, location, URL, cleaned snippet/body preview), and prompts:
     - **Meter 1 — Interest / IEM relevance (`1–5` → `20/40/60/80/95`):** How interesting/aligned with IEM, strategy, leadership, commercial, or AI work?
     - **Meter 2 — Requirements match (`1–5` → `20/40/60/80/95`):** How realistically do your current study stage & skills match what they want?
     - Quick label (`Dream / Strong / Stretch / Skip`) derived or overridden + one-line `"Why?"` explanation.
   - Saves progress incrementally after every single rating to `--out calibration_gold.json` matching `CONTRACT.md` §4 (`user_interest_iem`, `user_requirements_match`, `user_rating`, `user_score_anchor`, `user_reason`).
   - Includes `--export-boundary-examples` to print a clean Markdown table of the user's sharpest positive and negative examples ready to paste into `compact_rubric.md`.
2. **Calibration Precision Evaluator (`calibration/evaluate_calibration.py`):**
   - Compares model predictions (`CONTRACT.md` §3 JSON) against human ground-truth ratings (`calibration_gold.json`, `CONTRACT.md` §4).
   - Computes and prints:
     - **Spearman rank correlation (ρ)** between model `overall` score and `user_score_anchor`
     - **Score MAE** (mean absolute error)
     - **False-Negative Rate on `Dream` / `Strong` jobs** (any `Dream`/`Strong` job scored `< 55` that would have missed the Telegram morning ping — highlight these loudly!)
     - **Telegram Precision** (share of jobs scored `>= 55` that the user rated `Dream`/`Strong`/`Stretch` rather than `Skip`)
     - Top 5 largest disagreements side-by-side with the user's `user_reason` so the user knows exactly what rule to sharpen in `compact_rubric.md`.
3. **Private Local Apple M4 LoRA Adapter Trainer (`calibration/train_local_adapter.py`):**
   - Converts `calibration_gold.json` (plus optional historical `/outcome` `applied`/`skipped` records) into `mlx_lm.lora` chat JSONL (`train.jsonl` / `valid.jsonl`), keeping the public base model untouched.
   - Wraps `mlx_lm.lora` with safe Apple M4 16 GB defaults (`--batch-size 1`, `--lora-layers 8`, `--iters 100`, low LR to prevent overfitting on 30–50 examples!) outputting a small ~20 MB local adapter directory (`--adapter-path ./private_adapter`).
   - Supports `--dry-run` (generates JSONL and prints the exact `mlx_lm.lora` command without requiring `mlx_lm` installed during CI tests).
4. **Tests (`tests/test_calibration.py`):**
   - Unit test Spearman ρ, MAE, False-Negative Rate, Telegram Precision, boundary-example export, and `train_local_adapter.py --dry-run` JSONL formatting.

## Done Criteria
- `uv run pytest tests/test_calibration.py` passes 100%.
- `calibration/README.md` documents the 15-minute calibration loop clearly.

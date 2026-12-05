# Prompt 03 — Verda H100 Distillation, LoRA Fine-Tuning, Eval & Apple MLX Export

Read `ARCHITECTURE.md` and `CONTRACT.md` first.

## Your Scope & Ownership
- **You own:**
  - `training/synthetic_profiles.py`
  - `training/teacher_label_vllm.py`
  - `training/train_lora.py`
  - `training/eval_benchmark.py`
  - `training/export_mlx.py`
  - `training/pyproject-gpu.toml` (or `training/requirements-gpu.txt`)
  - `tests/test_training_pipeline.py`
- **Do NOT touch:** `scrapers/`, `training/collect_corpus.py`, `training/clean_corpus.py`, `local_runner/`, `calibration/`, `weekend_sweep/`, `docs/`, or `CONTRACT.md`.
- **Privacy rule:** Train ONLY on public job postings (`corpus.jsonl`) paired with **synthetic** candidate profiles. Zero real personal CV data!

## Goal
Build a reproducible, single-weekend **Verda H100** distillation pipeline (~€60–€100 compute budget) that:
1. Generates **25 diverse synthetic early-career & student rubrics** (covering IEM, finance/PE, consulting, CS/AI, operations, supply chain, biotech, marketing — with varied language gates `FI+EN`, `EN-only`, `FI+EN+SV`, varied Finnish cities, and varied tech gaps).
2. Uses a **70B+ open-weight teacher model** served via `vLLM` on Verda H100s (e.g., `Qwen/Qwen2.5-72B-Instruct` or `meta-llama/Llama-3.3-70B-Instruct`) with guided JSON decoding (`outlines` / vLLM `guided_json`) to label **10,000–15,000 `(synthetic_rubric, job_posting) -> CONTRACT.md §3 JSON`** pairs.
3. Splits deterministically by `doc_id` (zero posting leakage!) into `train.jsonl` (90%), `val.jsonl` (5%), and `eval_holdout.jsonl` (5%, >= 500 examples).
4. Fine-tunes a **rubric-conditioned 4B–7B student model** (`Qwen/Qwen2.5-7B-Instruct` or `Qwen/Qwen3-4B`) via LoRA (`peft` + `trl` `SFTTrainer` + `bf16` + FlashAttention-2) on a Verda H100.
5. Benchmarks **70B Teacher vs. Untuned Base 4B/7B vs. Distilled 4B/7B** on `eval_holdout.jsonl` and generates a clean **Hugging Face Model Card** (`README.md`) with metrics:
   - Valid JSON schema rate (%)
   - Separate MAE & Spearman rank correlation (ρ) for BOTH meters (`interest_iem` and `requirements_match`) plus weighted `overall` vs. 70B teacher
   - Language-gate, location-gate & schedule-gate accuracy (%)
   - Ghost/shadow-job risk (`ghost_risk: low|medium|high`) accuracy & macro-F1 (combining textual red/green flags like named contact/deadline/req-ID vs. evergreen talent-pool / *"tulevia tarpeita varten"* / contradictory boilerplate + longitudinal `days_open` / `repost_count` inputs!)
   - Inline gap-flag F1 (`✓ Clean fit`, `⚠ Tech`, `⚠ 3rd+ yr`, `⚠ Full-time perm`)
   - Telegram threshold (`>= 55`) precision & recall
6. Merges LoRA weights and exports a ready-to-download **4-bit Apple Silicon MLX** artifact (`mlx_lm.convert --quantize --q-bits 4`) + optional GGUF fallback, sized for an **Apple M4 (16 GB RAM)** (~2.5–4.5 GB).

## Required Scripts
1. `training/synthetic_profiles.py`: Deterministic generator producing 25 rich, realistic ~450-token synthetic rubrics matching the structure of `local_runner/CANDIDATE_RUBRIC.example.md`.
2. `training/teacher_label_vllm.py`: Async batched client calling a local Verda `vLLM` OpenAI-compatible server (`http://127.0.0.1:8000/v1`) with JSON schema validation, retry on malformed output, strict prompt-injection boundary in system prompt, and checkpoint resume.
3. `training/train_lora.py`: Clean `trl`/`peft` LoRA training script with sensible H100 defaults (`r=32, lora_alpha=64`, cosine LR, gradient checkpointing, W&B/JSON loss logging) + shell launch snippet for 1× or 2× H100.
4. `training/eval_benchmark.py`: Computes all benchmark metrics above (works offline on prediction JSONLs so it can be unit-tested on CPU without a GPU!) and outputs a Markdown comparison table + Hugging Face model card.
5. `training/export_mlx.py`: Merges LoRA adapter into base weights and documents/runs `mlx_lm.convert` (4-bit quantization) + Hugging Face Hub upload (`huggingface-cli upload`).
6. `tests/test_training_pipeline.py`: CPU-runnable `pytest` suite verifying synthetic profile generation, prompt formatting, `CONTRACT.md` §3 JSON validation, zero-leakage `doc_id` train/val/eval split, and `eval_benchmark.py` metric math.

## Done Criteria
- `uv run pytest tests/test_training_pipeline.py` passes 100% on CPU.
- Every Verda GPU script has `--help`, clear CLI args, and exact Verda H100 launch commands in docstrings.

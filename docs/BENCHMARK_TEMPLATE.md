# Distillation & Calibration Benchmark Template (Phase 2)

Use this table in the Hugging Face Model Card and root `README.md` once `training/eval_benchmark.py` finishes on `eval_holdout.jsonl` (>= 500 unseen postings, zero `doc_id` overlap).

## Model Comparison on Holdout Set (`eval_holdout.jsonl`)

| Model | Valid JSON (%) | `interest_iem` MAE ↓ / ρ ↑ | `requirements_match` MAE ↓ / ρ ↑ | `ghost_risk` Macro-F1 ↑ | Telegram Gate Prec / Rec ↑ | Apple M4 16GB Speed (tok/s) |
|---|---:|---:|---:|---:|---:|---:|
| **70B Teacher** (`Qwen2.5-72B-Instruct`, Verda H100) | _TBD_ | *Reference* | *Reference* | *Reference* | *Reference* | — *(Cloud GPU)* |
| **Untuned Base** (`4B/7B` 4-bit MLX) | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| **Distilled Student** (LoRA 4-bit MLX, Verda → M4) | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

## Personal Gold-Set Calibration (`calibration/evaluate_calibration.py`)

| Metric | Target | Observed |
|---|---|---|
| `interest_iem` Spearman ρ | `>= 0.80` | _TBD_ |
| `requirements_match` Spearman ρ | `>= 0.80` | _TBD_ |
| `Dream` / `Strong` False-Negative Rate | `0.00` | _TBD_ |
| Telegram Ping Precision (`overall >= 55 OR req >= 75`) | `>= 0.85` | _TBD_ |

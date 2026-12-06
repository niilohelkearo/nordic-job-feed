# Distillation & Local Apple Silicon Benchmark

Results from **Wave 2** distillation (`Qwen/Qwen2.5-72B-Instruct` teacher → `Qwen/Qwen3-8B` and `Qwen/Qwen2.5-14B-Instruct` LoRA `r=64, α=128` → 4-bit MLX) on a zero-leakage Finnish & Nordic job corpus.

## Public Weights (4-bit MLX, Zero PII)
- **Recommended (16 GB Apple Silicon):** [`nhhelkearo/nordic-job-scorer-8b-mlx-4bit`](https://huggingface.co/nhhelkearo/nordic-job-scorer-8b-mlx-4bit) (`Qwen/Qwen3-8B`, `4.500 bpw`, `4.62 GB` disk, `4.65 GB` peak Metal RAM on Apple M4)
- **Larger Alternative (24+ GB Macs):** [`nhhelkearo/nordic-job-scorer-14b-mlx-4bit`](https://huggingface.co/nhhelkearo/nordic-job-scorer-14b-mlx-4bit) (`Qwen/Qwen2.5-14B-Instruct`, `4.501 bpw`)

## Dataset & Split
- **Corpus (`corpus_merged.jsonl`):** **2,297** unique public job postings (`1,451` Finnish, `817` English, `27` Swedish, `2` other; median `3,991` chars; `1,935` with parsed deadlines) collected politely across 38 ATS/board sources + Firecrawl weekend sweep (plus `658` unique postings verified across 4 sharded Boat VMs).
- **Teacher Labeling:** **16,000 / 16,000** `(synthetic_rubric, posting)` pairs (`0` failures) across **50** fictional candidate profiles (`syn-01`–`syn-50`) labeled by `Qwen/Qwen2.5-72B-Instruct` (`vLLM`, guided JSON).
- **Zero-Leakage `doc_id` Split:**
  - `train.jsonl`: **14,409** examples (`2,069` docs)
  - `val.jsonl`: **797** examples (`114` docs)
  - `eval_holdout.jsonl`: **794** examples (`114` docs)

---

## Held-Out Benchmark (`794` Unseen-Posting Pairs)

### `Qwen/Qwen3-8B` (4-bit MLX: `nordic-job-scorer-8b-mlx-4bit`)

| Metric | Teacher (ref) | Untuned Base | Distilled (LoRA r=64) |
|---|---:|---:|---:|
| Valid JSON/schema rate | 100.0% | 100.0% | **100.0%** |
| `interest_iem` MAE | 0.00 | 19.35 | **3.45** |
| `interest_iem` Spearman ρ | 1.00 | 0.78 | **0.93** |
| `requirements_match` MAE | 0.00 | 10.96 | **3.09** |
| `requirements_match` Spearman ρ | 1.00 | 0.71 | **0.91** |
| `overall` MAE | 0.00 | 11.23 | **3.44** |
| `overall` Spearman ρ | 1.00 | 0.74 | **0.92** |
| Location gate accuracy | 100.0% | 87.0% | **95.3%** |
| Language gate accuracy | 100.0% | 87.7% | **94.0%** |
| Schedule gate accuracy | 100.0% | 61.8% | **86.6%** |
| `ghost_risk` accuracy | 100.0% | 54.9% | **92.3%** |
| `ghost_risk` macro-F1 | 1.00 | 0.36 | **0.80** |
| Flag macro-F1 | 1.00 | 0.46 | **0.78** |
| Flag F1 `✓ Clean fit` | 1.00 | 0.50 | **0.75** |
| Flag F1 `⚠ Ghost risk` | 1.00 | 0.00 | **0.80** |
| Telegram ping precision | 100.0% | 50.9% | **85.4%** |
| Telegram ping recall | 100.0% | 74.4% | **89.7%** |

### `Qwen/Qwen2.5-14B-Instruct` (4-bit MLX: `nordic-job-scorer-14b-mlx-4bit`)

| Metric | Teacher (ref) | Untuned Base | Distilled (LoRA r=64) |
|---|---:|---:|---:|
| Valid JSON/schema rate | 100.0% | 92.9% | **100.0%** |
| `interest_iem` MAE | 0.00 | 11.42 | **3.21** |
| `interest_iem` Spearman ρ | 1.00 | 0.77 | **0.93** |
| `requirements_match` MAE | 0.00 | 9.84 | **2.94** |
| `requirements_match` Spearman ρ | 1.00 | 0.62 | **0.92** |
| `overall` MAE | 0.00 | 11.98 | **3.21** |
| `overall` Spearman ρ | 1.00 | 0.66 | **0.93** |
| Location gate accuracy | 100.0% | 88.1% | **94.7%** |
| Language gate accuracy | 100.0% | 90.0% | **94.1%** |
| Schedule gate accuracy | 100.0% | 55.8% | **86.5%** |
| `ghost_risk` accuracy | 100.0% | 80.6% | **92.4%** |
| `ghost_risk` macro-F1 | 1.00 | 0.32 | **0.79** |
| Flag macro-F1 | 1.00 | 0.26 | **0.71** |
| Flag F1 `✓ Clean fit` | 1.00 | 0.00 | **0.33** |
| Flag F1 `⚠ Ghost risk` | 1.00 | 0.00 | **0.81** |
| Telegram ping precision | 100.0% | 85.0% | **87.5%** |
| Telegram ping recall | 100.0% | 43.6% | **89.7%** |

---

## On-Device Apple M4 (16 GB RAM) Calibration Summary
Evaluated locally with `nordic-job-scorer-8b-mlx-4bit` against a private 16-posting Phase 2.5 human-rated Gold Calibration Set (`11/16` title/company-only snippets, `5/16` partial descriptions):
- **Dream/Strong False-Negative Rate:** **0.0%** (`0` missed `Dream` or `Strong` postings)
- **Telegram Ping Precision:** **100.0%**
- **`interest_iem` Spearman ρ:** **0.914** (`MAE = 10.31`)
- **`overall` Spearman ρ:** **0.769** (`MAE = 10.88`)
- **`requirements_match` Spearman ρ:** **0.585** (`MAE = 13.69`, expected lower without full posting bodies)
- **Selection:** `nordic-job-scorer-8b-mlx-4bit` was chosen for daily 16 GB Apple M4 execution (`4.65 GB` peak Metal memory vs `~8.5 GB` for 14B, while matching or beating 14B on gate accuracies, `ghost_risk` F1, flag macro-F1, and Telegram recall).

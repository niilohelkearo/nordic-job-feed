# Phase 2.5 Personal Calibration Toolkit

Keep all personal calibration files (`calibration_gold.json`, `compact_rubric.md`, `private_adapter/`) **strictly local and gitignored**.

## 15-Minute Calibration Loop

1. **Rate 30–50 real postings interactively:**
   ```bash
   uv run python calibration/rate_cli.py --pool data/latest_jobs.json --out calibration_gold.json
   ```
2. **Export sharp boundary examples into your local `compact_rubric.md`:**
   ```bash
   uv run python calibration/rate_cli.py --export-boundary-examples --in calibration_gold.json
   ```
3. **Measure your local MLX model against your real ratings:**
   ```bash
   uv run python calibration/evaluate_calibration.py --gold calibration_gold.json --preds /tmp/local_preds.json
   ```
   Check `dream_strong_fnr` (target: `0.0`) and `telegram_precision` (target: `>= 0.85`).
4. **(Optional) Train a ~20 MB private Apple M4 LoRA adapter on-device:**
   ```bash
   uv run python calibration/train_local_adapter.py \
     --gold calibration_gold.json \
     --rubric ./compact_rubric.md \
     --model ./models/nordic-job-matcher-4bit \
     --adapter-path ./private_adapter
   ```

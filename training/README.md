# Training Pipeline — Boat Corpus → Verda H100 Distillation → Apple MLX

Implements `prompts/02-boat-corpus-collector.md` and `prompts/03-verda-distillation-pipeline.md`.
Trains a rubric-conditioned 4B–7B student that runs on-device via `local_runner/mlx_scorer.py`.

**Privacy:** only public job postings (collected while respecting `robots.txt`) paired with
**synthetic** candidate rubrics (`syn-01` … `syn-25`, or up to `syn-200` via `--count`). No real CV, rating, or personal data
enters any stage. Generated artifacts (`corpus*.jsonl`, `train*.jsonl`, `val*.jsonl`,
`eval*.jsonl`, `models/`) are gitignored.

```text
data/latest_jobs.json ─┐
Finnish board listings ┴─> collect_corpus.py (Boat, sharded) ─> clean_corpus.py merge ─> corpus_merged.jsonl  (CONTRACT §2)
synthetic_profiles.py ─> profiles.jsonl ───────────────────────────────┐
corpus_merged.jsonl + feed/history (days_open, repost_count) ──────────┴─> teacher_label_vllm.py label (70B vLLM, guided JSON)
   ─> labeled.jsonl ─> split (by doc_id: 90/5/5, zero leakage) ─> train_lora.py (LoRA, H100)
   ─> eval_benchmark.py generate/report (teacher vs base vs distilled + HF model card)
   ─> export_mlx.py merge (Verda) ─> mlx convert 4-bit (Mac) ─> local_runner/mlx_scorer.py
```

| Script | Runs on | Purpose |
|---|---|---|
| `collect_corpus.py` | Boat CPU VMs / any | `--from-feed`, `--paginate-boards`, `--shard-index K --num-shards N`, `--rps`, `--resume` |
| `clean_corpus.py` | anywhere | HTML → clean text, `fi/en/sv/other` detection, deadline extraction, `doc_id`, `merge` / `stats` |
| `prompt_format.py` | anywhere | Byte-identical copy of `mlx_scorer`'s chat prompt + CONTRACT §3 validator / JSON schema |
| `synthetic_profiles.py` | anywhere | 25 hand-built + up to thousands of generated synthetic rubrics (`--count`), 8 surface templates, wide-open / dual-meter / schedule & language gates |
| `teacher_label_vllm.py` | Verda (vLLM) | `label` (guided JSON, retry, resume, `--samples N` self-consistency, `--holdout-profiles K`, `--pairs-file`), `split` (noise filter), `candidates`, `merge-teachers` |
| `train_lora.py` | Verda H100 | `trl` SFT + `peft` LoRA (r=32, α=64, cosine, bf16, completion-only loss) |
| `eval_benchmark.py` | CPU (`report`) / GPU (`generate`) | MAE + Spearman ρ for both meters & overall, gate accuracy, ghost-risk macro-F1, flag F1, Telegram precision/recall |
| `export_mlx.py` | Verda (merge) + Mac (MLX) | Merge LoRA → `mlx_lm convert -q --q-bits 4` (+ optional GGUF, HF upload) |
| `run_max_quality.sh` | Verda 4×/8× H100 | One-command max-quality run with trial gate, budget guard and cost ledger (see §2b) |

CPU tests: `uv run pytest tests/test_corpus.py tests/test_training_pipeline.py tests/test_profiles_scale.py tests/test_max_quality.py`.
Every script has `--help`; GPU libraries are imported lazily, so `--help` works without them.

---

## 1. Corpus collection (Boat CPU VMs)

**Sizing reality check (2026-12-05):** the live feed has ~750 URLs and board pagination
discovers ~1,200 more, i.e. **~2,000 unique postings**, below the 5,000–8,000 target in
Prompt 02. At `--rps 1.0` a single VM collects that in well under an hour, so a large fleet
mostly multiplies load on the same few hosts. Recommended: **2–4 VMs**, and grow the corpus by
adding sources (Prompt 01) or by re-running weekly and merging (new postings get new `doc_id`s).
Note that listing discovery is repeated on every VM; only detail-page fetches are sharded, so
keep per-VM `--rps` low enough that `num_shards × rps` stays polite per host.

```bash
# Every VM: clone + deps
git clone https://github.com/niilohelkearo/nordic-job-feed && cd nordic-job-feed && uv sync && mkdir -p shards

# VM K of N (here N=4). Safe to re-run after a crash thanks to --resume.
K=0; N=4
nohup uv run python training/collect_corpus.py \
  --from-feed data/latest_jobs.json --paginate-boards --max-pages 5 \
  --shard-index $K --num-shards $N --rps 0.5 --resume \
  --out shards/corpus_shard_$(printf %02d $K).jsonl > shards/log_$K.txt 2>&1 &

# Gather shards on one machine (hosts.txt = one VM per line)
mkdir -p all_shards
for h in $(cat hosts.txt); do rsync -av "$h":nordic-job-feed/shards/corpus_shard_*.jsonl all_shards/; done

# Merge (cross-shard doc_id dedupe + CONTRACT §2 re-validation) and inspect
uv run python training/clean_corpus.py merge all_shards/corpus_shard_*.jsonl --out corpus_merged.jsonl
uv run python training/clean_corpus.py stats corpus_merged.jsonl

# Ship to the Verda node
rsync -avP corpus_merged.jsonl data/latest_jobs.json ubuntu@<VERDA_IP>:~/nordic-job-feed/
```

Smoke test (single machine): `uv run python training/collect_corpus.py --from-feed data/latest_jobs.json --limit 25 --out /tmp/sample_corpus.jsonl`

Compliance: every HTML fetch goes through `scrapers.models.make_client(respect_robots=True)`
(RFC 9309, backoff on 429/5xx). `duunitori.fi` currently disallows all generic crawlers, so it
is skipped and reported under "robots-skipped hosts" — decided by the live robots check, not
hard-coded. 401/403/404/410 and login walls are recorded as skipped, never bypassed.

## 2. Distillation on Verda H100

```bash
pip install -r training/requirements-gpu.txt        # CUDA image; flash-attn needs a CUDA toolchain
python training/synthetic_profiles.py --out run1/profiles.jsonl --seed 7

# Teacher: 70B on 4× H100 (on 2× H100 use Qwen/Qwen2.5-72B-Instruct-AWQ --tensor-parallel-size 2)
vllm serve Qwen/Qwen2.5-72B-Instruct --tensor-parallel-size 4 --dtype bfloat16 \
  --max-model-len 8192 --gpu-memory-utilization 0.92 --port 8000 --served-model-name teacher

# Optional: inspect exact prompts without calling the server
python training/teacher_label_vllm.py label --corpus corpus_merged.jsonl --profiles run1/profiles.jsonl \
  --out run1/dry.jsonl --target-pairs 20 --dry-run

# Label (resumable: re-run the same command after interruption)
python training/teacher_label_vllm.py label --corpus corpus_merged.jsonl --profiles run1/profiles.jsonl \
  --feed data/latest_jobs.json --history data/history_index.json --out run1/labeled.jsonl \
  --base-url http://127.0.0.1:8000/v1 --model teacher --target-pairs 12000 --concurrency 96
python training/teacher_label_vllm.py split --in run1/labeled.jsonl --out-dir run1/

# Student LoRA: 1× H100 …
python training/train_lora.py --train run1/train.jsonl --val run1/val.jsonl --out run1/lora-7b --strip-meta
# … or 2× H100
accelerate launch --num_processes 2 --mixed_precision bf16 training/train_lora.py \
  --train run1/train.jsonl --val run1/val.jsonl --out run1/lora-7b --strip-meta

# Benchmark: base vs distilled vs teacher reference on the doc_id holdout
python training/eval_benchmark.py generate --holdout run1/eval_holdout.jsonl --model Qwen/Qwen2.5-7B-Instruct --out run1/pred_base.jsonl
python training/eval_benchmark.py generate --holdout run1/eval_holdout.jsonl --model Qwen/Qwen2.5-7B-Instruct \
  --adapter run1/lora-7b --out run1/pred_distilled.jsonl
python training/eval_benchmark.py report --holdout run1/eval_holdout.jsonl --train run1/train.jsonl \
  --base run1/pred_base.jsonl --distilled run1/pred_distilled.jsonl \
  --out-md run1/benchmark.md --model-card run1/README.md --repo-id <HF_USER>/nordic-job-scorer-7b-mlx-4bit

# Merge LoRA into the base weights (Verda), then download the merged model to the Mac
python training/export_mlx.py --base Qwen/Qwen2.5-7B-Instruct --adapter run1/lora-7b --merged-dir run1/merged-7b --steps merge
```

Key design points:
- **Train/inference parity:** stored training messages are built by `prompt_format.build_messages`,
  which reproduces `local_runner/mlx_scorer.py` byte-for-byte (system prompt imported from it; a test
  drives the real `score_batch_mlx` with a fake `mlx_lm` and compares). The teacher additionally gets
  a calibration / ghost-signal / prompt-injection guidance block that is *not* stored for the student.
- **Labels:** full CONTRACT §3 — `interest_iem`, `requirements_match`, 4 sub-scores, location /
  language / schedule verdicts, `ghost_risk` + `ghost_signals`, deadline, flags, strengths, gaps, digest.
  Validated by a hand-written §3 validator; malformed output retried (`--max-retries`).
- **Longitudinal inputs:** `days_open` / `repost_count` are joined from the feed (by URL), then
  `history_index.json` (same `company::title` key as `scrape_feed.py`), else sampled deterministically
  per `doc_id` (incl. an ~8% ghost tail: 46–120 days open, 2–4 reposts) so the student learns the
  longitudinal ghost signals. The values and their source are stored on every example.
- **Zero leakage:** split by `doc_id` hash (90/5/5); the split asserts no `doc_id` crosses splits and
  `eval_benchmark.py report --train` re-checks it. Warns if `eval_holdout` < 500 examples.
- **Telegram metric:** CONTRACT wide-open rule `(overall >= 55 OR requirements_match >= 75)` and no `FAIL` gate.

Estimated GPU time: labeling 12k pairs ≈ 2–3 h on 4× H100 (≈ 4–6 h on 2×), 7B LoRA 2 epochs ≈ 1.5–3 h
on 1× H100, eval generation ≈ 0.3 h, merge ≈ 0.1 h → roughly 6–9 H100-hours.


## 2b. Max-quality run (recommended for the €600 Verda budget)

`training/run_max_quality.sh` runs the whole plan on **one** 4× (or 8×) H100 instance:

| Stage | What | Est. GPU-h |
|---|---|---|
| `profiles` | 200 synthetic rubrics; 20 reserved as **unseen-rubric** eval set (never trained on) | 0 |
| `trial` | teacher labels ~200 pairs ×3 samples → prints label noise + examples, then **stops** | ~4 |
| `label` | ~36k pairs (≈18 rubrics per posting) ×3 samples, averaged/majority-voted (self-consistency) | ~40 |
| `split` | `doc_id` 90/5/5 + drops noisy train/val labels (`MAX_SCORE_STD`, `MIN_GATE_AGREEMENT`) | 0 |
| `train7b`, `train14b` | LoRA on Qwen2.5-7B and -14B (1.5 epochs) | ~7 + ~14 |
| `eval1` | base vs 7B vs 14B on held-out postings **and** unseen rubrics; picks the winner (14B must beat 7B by `MIN_14B_GAIN` MAE points, since it scores ~2× slower on the Mac) | ~4 |
| `active` | new train-split pairs → 7B/14B disagreement → teacher labels the hardest `ACTIVE_TOP` (4k); aborts if `eval_holdout` changed | ~12 |
| `retrain` | winner retrained on train + hard pairs | ~14 |
| `final`, `merge` | final benchmark + model card; merged bf16 model for MLX | ~3 |

Total ≈ 100 GPU-h ≈ **€250–500** depending on the live Verda H100 price (see issue #5).

```bash
# On the Verda node (repo + corpus_merged.jsonl present)
pip install -r training/requirements-gpu.txt
PRICE_EUR_PER_GPU_H=<live price> BUDGET_EUR=550 bash training/run_max_quality.sh   # stops after the trial
# check runs/maxq/trial.jsonl, then:
touch runs/maxq/APPROVE_TRIAL && PRICE_EUR_PER_GPU_H=<live price> BUDGET_EUR=550 bash training/run_max_quality.sh
# run inside tmux; re-running resumes (stage markers in runs/maxq/.done/, labeling resumes by pair_id)
```

- **Budget guard:** before each stage, spent (`runs/maxq/budget.tsv`, wall-time × all GPUs × price) + the stage estimate
  must stay ≤ `BUDGET_EUR`, otherwise it stops. The teacher server only lives during labeling stages.
- **Stop billing:** after `DONE`, rsync the outputs and **delete the instance** in the Verda dashboard.
- Rehearsed end-to-end on CPU with a mock vLLM server and faked GPU steps (2026-12-06); the real GPU stages are still untested (issue #6).
- Knobs: `TEACHER`, `SAMPLES`, `PROFILES`, `HOLDOUT_PROFILES`, `PAIRS_PER_DOC`, `MAX_PAIRS`, `EPOCHS`, `ACTIVE_TOP`, `STAGES="eval1 final"` to re-run selected stages.
- Optional second teacher: label the same pairs with another model and combine with `teacher_label_vllm.py merge-teachers` (keeps only pairs where both agree).

## 3. Apple MLX export (on the Mac)

```bash
uv pip install mlx-lm      # Apple Silicon only
python training/export_mlx.py --merged-dir ./merged-7b --mlx-out ./nordic-scorer-mlx-4bit --steps mlx
python training/export_mlx.py --merged-dir ./merged-7b --mlx-out ./nordic-scorer-mlx-4bit --steps mlx --dry-run  # print commands only
# optional: --steps gguf --llama-cpp-dir <built llama.cpp>, --steps upload --upload-repo <HF_USER>/... (huggingface-cli)
```

Expected 4-bit size: ~2.5 GB (4B) to ~4.5 GB (7B) — fits an M4 with 16 GB RAM. Then:
`uv run python local_runner/mlx_scorer.py --model ./nordic-scorer-mlx-4bit --in items.json --out scored.json --rubric <your local compact_rubric.md>`

## Status / limitations
- CPU paths are tested (`tests/test_corpus.py`, `tests/test_training_pipeline.py`); the GPU stages
  (vLLM serving, labeling at scale, LoRA training, generation, merge, MLX conversion) have **not yet
  been executed** on Verda/Apple hardware — expect to adjust `requirements-gpu.txt` pins to the image.
- `doc_id` dedupes near-identical postings; the same job cross-posted with substantially different
  text on two portals can still get two `doc_id`s (minor leakage risk across splits).
- The Hub `page=` pagination is only partially effective and Academic Work lists ~10 jobs; see §1 sizing.

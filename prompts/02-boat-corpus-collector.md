# Prompt 02 — Boat Parallel Training Corpus Collector & Cleaner

Read `ARCHITECTURE.md` and `CONTRACT.md` first.

## Your Scope & Ownership
- **You own:** `training/collect_corpus.py`, `training/clean_corpus.py`, `training/README.md`, and `tests/test_corpus.py`.
- **Do NOT touch:** `scrapers/`, `local_runner/`, `calibration/`, `weekend_sweep/`, `docs/`, `CONTRACT.md`, or the Verda training scripts (`training/synthetic_profiles.py`, `training/teacher_label_vllm.py`, `training/train_lora.py`, `training/export_mlx.py`, `training/eval_benchmark.py`).
- **Privacy rule:** Zero personal data; collect ONLY publicly visible job postings while respecting `robots.txt`.

## Goal
Build a fast, resumable, Boat-VM-friendly corpus collection and cleaning pipeline that gathers **5,000–8,000 real public Finnish, English, and Swedish Nordic job postings** (full cleaned body text + metadata) into sharded `corpus.jsonl` conforming strictly to `CONTRACT.md` §2 — ready to feed directly into Verda H100 teacher labeling (Prompt 03).

## Required Tasks
1. **Parallel Corpus Collector (`training/collect_corpus.py`):**
   - Support two modes:
     - `--from-feed data/latest_jobs.json` (fetches full bodies for every URL in `latest_jobs.json`)
     - `--paginate-boards` (paginates across `duunitori.fi`, `jobly.fi`, `thehub.io`, `academicwork.fi` search pages across broad Nordic categories: business, engineering, IT, finance, sales, operations, logistics, HR, healthcare, manufacturing — intentionally including BOTH early-career AND senior/Swedish/unrelated roles so the distilled model learns sharp negatives as well as positives!).
   - Support Boat horizontal sharding via `--shard-index K --num-shards N` so 10–30 forked Boat CPU VMs can run completely disjoint slices in parallel with zero overlap and zero egress fees.
   - Respect `robots.txt` per host, rate-limit politely (`--rps 2.0`), skip login walls/403s cleanly without bypassing protections, and support `--resume` via a checkpoint SQLite/JSONL file.
2. **HTML-to-Clean-Text Normalizer & Deduplicator (`training/clean_corpus.py`):**
   - Strip `<script>`, `<style>`, `<nav>`, `<footer>`, cookie banners, hidden elements (`display:none`, `opacity:0`), zero-width characters, and HTML comments.
   - Detect posting language (`fi`, `en`, `sv`, `other`) deterministically via lightweight stopword/n-gram heuristics (no paid APIs).
   - Extract `deadline` (`YYYY-MM-DD`) when explicitly stated in Finnish or English (`Haku päättyy ...`, `Apply by ...`).
   - Near-deduplicate by `sha256(normalized_title + normalized_company + body[:500])` and cap `body_clean` to `<= 4000` characters.
   - Emit exact `CONTRACT.md` §2 `corpus.jsonl` + print corpus stats (total docs, language split `fi/en/sv`, portal split, median length).
3. **Boat Runbook (`training/README.md`):**
   - Include exact copy-paste shell commands to run 10–20 forked Boat CPU VMs (`--shard-index 0..19 --num-shards 20`), merge shards into `corpus_merged.jsonl`, and transfer cleanly to a Verda GPU node.
4. **Tests (`tests/test_corpus.py`):**
   - Unit test HTML stripping, hidden-text removal, language detection (`fi`/`en`/`sv`), sharding determinism, and `CONTRACT.md` §2 schema validation.

## Done Criteria
- `uv run pytest tests/test_corpus.py` passes 100%.
- Smoke run `uv run python training/collect_corpus.py --from-feed data/latest_jobs.json --limit 25 --out /tmp/sample_corpus.jsonl` produces valid `CONTRACT.md` §2 JSONL with clean bodies and accurate language tags.

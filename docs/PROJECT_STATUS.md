# Project Status, Findings & Decisions (as of 2026-12-06)

A single place for everything learned while building the pipeline: what is done, what was decided
and why, what was verified live, what is still open, and what to do next. Open problems are tracked
as GitHub issues (#3–#7); this file links to them rather than duplicating the checklists.

---

## 1. Status by workstream

| # | Workstream | State | Where |
|---|---|---|---|
| 01 | Deterministic scrapers | **Merged** — 38 live sources, ~747 jobs/run (was 15 sources / 425) | PR #1, `scrapers/`, `scrape_feed.py` |
| 02 | Boat corpus collector & cleaner | **Merged** | PR #2, `training/collect_corpus.py`, `training/clean_corpus.py` |
| 03 | Verda distillation, eval, MLX export | **Merged** | PR #2, `training/` |
| 03+ | Max-quality run (200 rubrics, self-consistency, 7B vs 14B, active learning, budget guard) | **PR #8 open** | `training/run_max_quality.sh` |
| 04 | Local M4 runner (MLX scorer, Telegram, LinkedIn alerts, launchd) | On `main` | `local_runner/` |
| 05 | Calibration & private adapter | On `main` | `calibration/` |
| 06 | Weekend Firecrawl sweep & docs | On `main` (incl. Duunitori search-index sweep) | `weekend_sweep/`, `docs/` |

Nothing has run on GPU hardware yet; no model exists yet. The nightly scrape is not scheduled (#3).

---

## 2. Next steps (in order)

1. **Install the nightly workflow** — #3. Copy `workflows/nightly-scrape.yml.template` to `.github/workflows/`,
   also commit `data/history_index.json`. Urgent: ghost-job signals (`days_open > 45`, `repost_count >= 2`)
   need ~45 days of daily history before they mean anything.
2. **Merge PR #8** (max-quality run).
3. **Collect the corpus** on 2–4 Boat VMs (`training/README.md` §1) → `corpus_merged.jsonl` (~2,000 postings, #4).
   Optionally re-collect weekly for 2–4 weeks and merge to grow it.
4. **Verda trial**: `training/run_max_quality.sh` stops after ~200 labeled pairs (~€10). Check label quality,
   tune `MAX_SCORE_STD` / `MIN_GATE_AGREEMENT`, fix any GPU-library issues (#6).
5. **Full run** (`touch runs/maxq/APPROVE_TRIAL`, re-run) → ~100 GPU-h ≈ €250–500 (#5). Delete the instance afterwards.
6. **On the Mac**: `export_mlx.py --steps mlx` → 4-bit model → `local_runner/mlx_scorer.py`; install the launchd job.
7. **Calibrate** with ~50 personally rated postings (`calibration/rate_cli.py`) — the only step that aligns the
   model with the user rather than with the teacher. Keep all calibration files local (gitignored).
8. Fix #7 (`tools/scrape_state.py` missing) so the weekend sweep dedupes against seen jobs.

---

## 3. Key decisions and why

- **robots.txt is never bypassed.** `scrapers/models.py` implements RFC 9309 for the generic `*` agent
  (wildcards, `$`, longest match, 5xx ⇒ disallow, 4xx ⇒ allow). Disallowed sources are reported as
  *skipped*, not *failed*, and resume automatically if the site's policy changes.
- **Duunitori is not scraped directly.** Its robots.txt is `User-agent: *` / `Disallow: /` (only named
  search-engine bots allowed). Coverage comes from **search-engine index results** via
  `firecrawl search` (never `--scrape`), in `weekend_sweep/weekend_firecrawl_sweep.py --only duunitori`.
  Google `/goto` redirect URLs are dropped rather than resolved (resolving would fetch duunitori.fi).
- **SAP SuccessFactors career sites are read through `/search/` HTML**, because their robots.txt disallows
  `/services/` (where the RSS feed lives). Multi-location rows (`"+N more…"`) are kept: the search is already
  server-side filtered to Finland.
- **Train/inference prompt parity.** Training examples are built by `training/prompt_format.py`, which reproduces
  `local_runner/mlx_scorer.py`'s chat messages byte-for-byte; a test drives the real scorer with a fake `mlx_lm`
  and compares. Any change to the scorer prompt must be mirrored there (the test will fail otherwise).
- **Teacher vs student prompt.** The teacher gets extra calibration/ghost-signal/prompt-injection guidance; only
  the plain inference prompt is stored for the student.
- **Zero leakage.** Splits are by `doc_id` hash (90/5/5); the max-quality run also reserves 20 profiles that are
  only paired with eval postings ("unseen rubrics"), and aborts if the eval set changes after the active round.
- **Synthetic profiles only.** 25 hand-built + generated rubrics (`syn-NN`), 8 surface templates, no personal data.
  The user's real rubric and ratings stay local.
- **Teacher default `Qwen/Qwen2.5-72B-Instruct`**, students Qwen2.5-7B/14B-Instruct. Llama-family teachers carry
  naming/licence obligations for derivatives; Qwen3 "thinking" templates would need care at inference.
- **14B only if clearly better.** 14B at 4-bit (~8–9 GB) fits an M4 16 GB but scores ~2× slower than 7B, so the
  run picks 14B only if it beats 7B by ≥ 1 MAE point on unseen rubrics (`MIN_14B_GAIN`).
- **Subagent workflow.** Workstreams were split across cheaper-model subagents (Haiku/Sonnet) with disjoint file
  ownership; every subagent diff was reviewed before merge (one real bug caught: Nordea location filter).

---

## 4. Source findings (verified live 2026-12-05)

**Added (all returned Finland-located jobs):**
- Ashby: Reaktor, Supercell, Hoxhunt (+ existing ICEYE)
- Greenhouse: Solita, RELEX (`relex`), Housemarque (+ Wolt, Oura, Smartly)
- Lever: Netlight
- SmartRecruiters (`country=fi`): AFRY, Konecranes
- Teamtailor RSS: Eficode, Granlund, IQM, Sitowise, Siili, Fingrid, Huawei (+ Mandatum, Futurice, Columbia Road)
- SuccessFactors `/search/?locationsearch=Finland`: Neste, Kemira, Wärtsilä, Fortum, Outokumpu, Nordea, Hiab, Vaisala
- Boards: Atalent (sitemap + JSON-LD `JobPosting`), plus Jobly, The Hub, Academic Work hardened

**Checked and rejected / caveats:**
- Swappie Teamtailor feed: 1 job, not in Finland → removed.
- `tyopaikat.oikotie.fi` redirects to the housing site → no job board.
- Many Nordic employers exist on Ashby/Greenhouse/Lever but list no Finland jobs (Legora, Lovable, Miro, Pleo,
  Trustly, Cognite, Spotify, DNB, …) — not added. Ashby `alma` / `polar` slugs are not the Finnish companies.
- Workday tenants for Stora Enso, Valmet, Metso, Nokia etc. could not be identified; brute-force probing triggers
  HTTP 429 quickly (Workday rate-limits bursts) — only KONE and UPM remain.
- Kemira lists only ~1 Finland job at a time (genuine, not a parse gap).
- Greenhouse returns entity-escaped HTML in `content` (`&lt;p&gt;`) — unescape before stripping.
- Jobly cards carry posted date (`DD.MM.YYYY`) and location; no deadline. Its robots.txt disallows `/search/`
  but allows `/tyopaikat?search=`.
- The Hub: `__NUXT__` has no dates; detail pages carry JSON-LD with `datePosted` and `validThrough`. `page=`
  pagination only partially works.
- Academic Work: Next.js RSC, no `__NEXT_DATA__`; only relative dates ("2 viikkoa sitten"), ~10 listings.
- Firecrawl search: `--country FI` turns many result URLs into opaque `google.com/goto` redirects — don't use it;
  `--tbs qdr:m` + `--no-highlights` gives direct URLs and snippets ("Avoin työpaikka: Title - Company, City").
  Many indexed Duunitori ads are already closed ("haku … on päättynyt") and must be filtered.

**Feed quality (live run):** 747 unique jobs, 0 schema violations; 627 with `posted_date`, 29 with `deadline`.

---

## 5. Corpus & training findings

- Live sources yield **~2,000 unique postings** (747 feed URLs + ~1,200 board candidates) vs the 5–8k target (#4).
  A single VM at `--rps 1.0` collects this in under an hour; 2–4 Boat VMs are plenty. Listing discovery is
  repeated on every shard (only detail fetches are sharded) — keep `num_shards × rps` polite per host.
- Corpus smoke (25 feed URLs): 25/25 valid CONTRACT §2 rows, en 14 / fi 11, clean bodies via JSON-LD or main content.
- Teacher throughput estimate: ~2.2k prompt + ~400 output tokens per pair.
- Self-consistency sampling (`--samples 3`) uses vLLM's `n` so prefill is shared; cost ≈ 1.5–2× a single sample.

---

## 6. Verda budget (€600)

H100 prices are inconsistent across sources (official pages $2.29–3.25/GPU-h; trackers up to ~$4.84 on-demand,
about half for spot) — check the live price and pass it as `PRICE_EUR_PER_GPU_H`.

| Plan | GPU-h | Cost |
|---|---|---|
| Basic (12k pairs, 7B, 1 sample) | ~20–45 | ~€45–180 |
| **Max quality** (PR #8) | ~100 | **~€250–500** |

Biggest risk: **idle instances** (a 4× H100 idle overnight ≈ €100–200). The run script keeps the teacher server
alive only while labeling, refuses stages that would exceed `BUDGET_EUR`, logs spend in `runs/maxq/budget.tsv`,
and stops after a ~200-pair trial for a human check. Delete the instance when done (a shut-down instance may
still be billed). Details: #5.

---

## 7. Known gaps / risks

| Issue | Summary |
|---|---|
| #3 | No GitHub Actions workflow installed → feed and ghost-job history not updating |
| #4 | Corpus ~2k postings vs 5–8k target |
| #5 | Verda budget plan and idle-instance risk |
| #6 | GPU stages untested on real hardware (only a CPU rehearsal with mock vLLM) |
| #7 | `tools/scrape_state.py` missing → weekend sweep never dedupes against seen jobs |

Other notes:
- `local_runner/mlx_scorer.py` defaults its rubric path to `job_scraper/compact_rubric.md`, which lives outside
  this repo (by design: personal, gitignored); pass `--rubric` explicitly.
- The same job cross-posted on two portals with very different text can get two `doc_id`s (minor split-leakage risk).
- The distilled model learns to agree with the teacher, not with the user; calibration (step 7) closes that gap.

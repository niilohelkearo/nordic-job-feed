#!/usr/bin/env python3
"""Master local morning-wake orchestrator for local Apple Silicon job pipeline.

Chains:
  1. Ingest public nordic-job-feed latest_jobs.json + optional LinkedIn IMAP alerts
  2. Deduplicate & store via tools/scrape_state.py
  3. Expire past deadlines via tools/rank_state.py sweep --write
  4. Fetch & sanitize ONLY new postings via fetch_page.py + posting_guard.py -> job_scraper/cache/<key>.txt
  5. Run deterministic 0-token pre-filter (senior/exec + Swedish gate)
  6. Score surviving new jobs locally via Apple MLX (tools/mlx_scorer.py) -> tools/rank_state.py apply
  7. Rebuild offline HTML report + send private Telegram morning digest
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import urllib.request
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
CACHE_DIR = ROOT / "job_scraper" / "cache"
STATE = ROOT / "job_scraper" / "seen_jobs.json"
DEFAULT_LOCAL_FEED = Path.home() / "code" / "nordic-job-feed" / "data" / "latest_jobs.json"

sys.path.insert(0, str(TOOLS))
from linkedin_alerts import fetch_imap_alerts, load_env_local  # noqa: E402
from prefilter import evaluate_prefilter  # noqa: E402
from telegram_digest import build_message, send_telegram  # noqa: E402


def _load_feed(feed_source: str) -> tuple[list[dict], list[str]]:
    if feed_source.startswith(("http://", "https://")):
        with urllib.request.urlopen(feed_source, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    else:
        data = json.loads(Path(feed_source).read_text(encoding="utf-8"))
    warnings: list[str] = []
    for name, info in (data.get("sources_health") or {}).items():
        if not info.get("ok"):
            warnings.append(f"{name}: failed ({info.get('error')})")
        elif info.get("count", 0) == 0:
            warnings.append(f"{name}: 0 hits")
    return data.get("results") or [], warnings


def _normalize_for_store(jobs: list[dict]) -> list[dict]:
    today = date.today().isoformat()
    out: list[dict] = []
    for j in jobs:
        keep, _ = evaluate_prefilter(j)
        out.append(
            {
                "title": j["title"],
                "company": j.get("company"),
                "url": j["url"],
                "location": j.get("location"),
                "first_seen": j.get("first_seen") or today,
                "posted_date": j.get("posted_date"),
                "deadline": j.get("deadline"),
                "employment_type": j.get("employment_type"),
                "fit": j.get("fit") or ("medium" if keep else "low"),
                "status": j.get("status") or ("new" if keep else "skipped"),
                "portal": j.get("portal") or "nordic-feed",
                "source": j.get("source") if j.get("source") in ("cli", "websearch") else "cli",
            }
        )
    return out


def _fetch_and_guard(key: str, job: dict) -> tuple[str, str]:
    """Fetch posting body safely via fetch_page.py + posting_guard.py and cache cleaned text."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"{key}.txt"
    if cache_file.is_file():
        return cache_file.read_text(encoding="utf-8"), "clean"

    with tempfile.TemporaryDirectory(prefix="job_fetch_") as tmpdir:
        html_path = Path(tmpdir) / "page.html"
        clean_path = Path(tmpdir) / "clean.txt"
        fetch_proc = subprocess.run(
            [sys.executable, str(TOOLS / "fetch_page.py"), job["url"], "--out", str(html_path)],
            capture_output=True,
            text=True,
            timeout=50,
        )
        if fetch_proc.returncode != 0 or not html_path.is_file():
            fallback = job.get("description_snippet") or f"{job.get('title')} at {job.get('company')}"
            return fallback, "unfetched"

        guard_proc = subprocess.run(
            [
                sys.executable,
                str(TOOLS / "posting_guard.py"),
                "--in",
                str(html_path),
                "--html",
                "--out",
                str(clean_path),
                "--json",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        verdict = (guard_proc.stdout.splitlines()[0].strip() if guard_proc.stdout.strip() else "clean")
        if clean_path.is_file():
            cleaned = clean_path.read_text(encoding="utf-8").strip()
            if cleaned:
                cache_file.write_text(cleaned[:12000], encoding="utf-8")
                return cleaned[:4000], verdict
    return job.get("description_snippet") or "", "unfetched"


def main() -> int:
    env = load_env_local()
    ap = argparse.ArgumentParser(description="Run local morning job pipeline on Apple M4.")
    ap.add_argument(
        "--feed",
        default=os.environ.get("NORDIC_FEED_URL") or env.get("NORDIC_FEED_URL") or str(DEFAULT_LOCAL_FEED),
        help="Path or HTTPS raw URL to nordic-job-feed latest_jobs.json",
    )
    ap.add_argument("--with-imap", action="store_true", help="Also ingest official LinkedIn Job Alert emails via IMAP")
    ap.add_argument("--mlx-model", default=os.environ.get("MLX_JOB_MODEL") or env.get("MLX_JOB_MODEL"))
    ap.add_argument("--mlx-adapter", default=os.environ.get("MLX_JOB_ADAPTER") or env.get("MLX_JOB_ADAPTER"))
    ap.add_argument("--max-fetch", type=int, default=25, help="Max new postings to fetch & score per run")
    ap.add_argument("--dry-run-telegram", action="store_true", help="Print Telegram digest instead of sending")
    ap.add_argument("--skip-telegram", action="store_true")
    args = ap.parse_args()

    raw_jobs, warnings = _load_feed(args.feed)
    if args.with_imap:
        raw_jobs.extend(fetch_imap_alerts(days=2))

    # 1. Deduplicate & store into seen_jobs.json
    normalized = _normalize_for_store(raw_jobs)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tmp:
        json.dump(normalized, tmp, indent=2, ensure_ascii=False)
        tmp_in = Path(tmp.name)
    try:
        store_proc = subprocess.run(
            [sys.executable, str(TOOLS / "scrape_state.py"), "store", "--results", str(tmp_in)],
            capture_output=True,
            text=True,
            check=True,
        )
        store_out = json.loads(store_proc.stdout)
        added_keys = set(store_out.get("added") or [])
        print(f"Stored {len(added_keys)} new jobs (already_seen={store_out.get('already_seen')})")
    finally:
        tmp_in.unlink(missing_ok=True)

    # 2. Auto-expire past deadlines (0 tokens)
    subprocess.run([sys.executable, str(TOOLS / "rank_state.py"), "sweep", "--write"], check=True)

    # 3. Fetch, guard, cache, and optionally score new postings locally with MLX
    if args.mlx_model:
        cand_proc = subprocess.run(
            [sys.executable, str(TOOLS / "rank_state.py"), "candidates", "--limit", str(args.max_fetch)],
            capture_output=True,
            text=True,
            check=True,
        )
        cands = json.loads(cand_proc.stdout).get("candidates") or []
        to_score: list[dict] = []
        for c in cands:
            body, guard = _fetch_and_guard(c["key"], c)
            keep, _ = evaluate_prefilter(c, body)
            if keep:
                to_score.append({**c, "body": body, "guard": guard})
        if to_score:
            with tempfile.TemporaryDirectory(prefix="mlx_run_") as tmpdir:
                in_p = Path(tmpdir) / "in.json"
                out_p = Path(tmpdir) / "out.json"
                in_p.write_text(json.dumps(to_score, ensure_ascii=False), encoding="utf-8")
                cmd = [
                    sys.executable,
                    str(TOOLS / "mlx_scorer.py"),
                    "--in",
                    str(in_p),
                    "--out",
                    str(out_p),
                    "--model",
                    args.mlx_model,
                ]
                if args.mlx_adapter:
                    cmd += ["--adapter", args.mlx_adapter]
                subprocess.run(cmd, check=True)
                subprocess.run(
                    [sys.executable, str(TOOLS / "rank_state.py"), "apply", "--results", str(out_p)],
                    check=True,
                )

    # 4. Refresh offline HTML report
    subprocess.run([sys.executable, str(TOOLS / "html_report.py")], check=False)

    # 5. Send or preview Telegram morning digest
    if not args.skip_telegram:
        doc = json.loads(STATE.read_text(encoding="utf-8"))
        msg = build_message(doc.get("seen", doc), new_keys=added_keys or None, health_warnings=warnings)
        if args.dry_run_telegram:
            print("\n--- TELEGRAM PREVIEW ---\n" + msg)
        else:
            send_telegram(msg)
            print("Sent Telegram morning digest.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

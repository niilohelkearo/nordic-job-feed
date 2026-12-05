#!/usr/bin/env python3
"""Run all deterministic Finnish & Nordic job scrapers and write data/latest_jobs.json."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from scrapers.ats import all_ats_tasks
from scrapers.finnish_boards import all_board_tasks
from scrapers.models import JobListing, clean_ws

ROOT = Path(__file__).resolve().parent
OUT_PATH = ROOT / "data" / "latest_jobs.json"


def _dedupe(items: list[JobListing]) -> list[dict]:
    seen_urls: set[str] = set()
    seen_pairs: set[tuple[str, str]] = set()
    results: list[dict] = []
    for item in items:
        d = item.to_dict()
        url_key = d["url"].rstrip("/").lower()
        pair_key = (clean_ws(d["company"]).lower(), clean_ws(d["title"]).lower())
        if not d["title"] or not d["url"]:
            continue
        if url_key in seen_urls or (pair_key[0] and pair_key in seen_pairs):
            continue
        seen_urls.add(url_key)
        if pair_key[0]:
            seen_pairs.add(pair_key)
        results.append(d)
    return results


def _atomic_write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".latest_jobs.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def main() -> int:
    tasks = all_ats_tasks() + all_board_tasks()
    all_jobs: list[JobListing] = []
    health: dict[str, dict] = {}

    with ThreadPoolExecutor(max_workers=8) as pool:
        future_map = {pool.submit(fn): name for name, fn in tasks}
        for fut in as_completed(future_map):
            name = future_map[fut]
            try:
                listings = fut.result()
                all_jobs.extend(listings)
                health[name] = {"ok": True, "count": len(listings), "error": None}
                print(f"OK   {name:28s} -> {len(listings):4d} jobs")
            except Exception as exc:
                health[name] = {"ok": False, "count": 0, "error": f"{type(exc).__name__}: {exc}"}
                print(f"ERR  {name:28s} -> {type(exc).__name__}: {exc}", file=sys.stderr)

    deduped = _dedupe(all_jobs)
    payload = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_results": len(deduped),
        "sources_health": dict(sorted(health.items())),
        "results": deduped,
    }
    _atomic_write(OUT_PATH, payload)
    failed = [k for k, v in health.items() if not v["ok"]]
    zero = [k for k, v in health.items() if v["ok"] and v["count"] == 0]
    print(f"\nSaved {len(deduped)} unique jobs to {OUT_PATH}")
    if failed:
        print(f"Failed sources ({len(failed)}): {', '.join(failed)}", file=sys.stderr)
    if zero:
        print(f"Zero-hit sources ({len(zero)}): {', '.join(zero)}")
    return 0 if deduped else 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Run all deterministic Finnish & Nordic job scrapers and write data/latest_jobs.json."""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from scrapers.ats import all_ats_tasks
from scrapers.finnish_boards import all_board_tasks
from scrapers.models import JobListing, RobotsDisallowed, clean_ws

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


RESULT_KEYS = (
    "title",
    "company",
    "url",
    "location",
    "posted_date",
    "deadline",
    "employment_type",
    "portal",
    "source",
    "description_snippet",
)
_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def validate_result(d: dict) -> list[str]:
    """Return CONTRACT.md §1 violations for one result row (empty list == valid)."""
    errors: list[str] = []
    if tuple(d.keys()) != RESULT_KEYS:
        errors.append(f"keys {sorted(d)} != contract keys")
    for key in ("title", "url", "portal"):
        if not isinstance(d.get(key), str) or not d.get(key):
            errors.append(f"{key} must be a non-empty string")
    for key in ("company", "location", "employment_type", "description_snippet"):
        if d.get(key) is not None and not isinstance(d.get(key), str):
            errors.append(f"{key} must be string or null")
    for key in ("posted_date", "deadline"):
        val = d.get(key)
        if val is not None and not (isinstance(val, str) and _ISO_DATE.match(val)):
            errors.append(f"{key} must be YYYY-MM-DD or null, got {val!r}")
    if d.get("source") not in ("cli", "websearch"):
        errors.append("source must be 'cli' or 'websearch'")
    if isinstance(d.get("url"), str) and not d["url"].startswith(("https://", "http://")):
        errors.append("url must be absolute")
    snippet = d.get("description_snippet")
    if isinstance(snippet, str) and len(snippet) > 600:
        errors.append("description_snippet longer than 600 chars")
    return errors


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
            except RobotsDisallowed as exc:
                health[name] = {"ok": False, "count": 0, "error": f"RobotsDisallowed: {exc}"}
                print(f"SKIP {name:28s} -> {exc}")
            except Exception as exc:
                health[name] = {"ok": False, "count": 0, "error": f"{type(exc).__name__}: {exc}"}
                print(f"ERR  {name:28s} -> {type(exc).__name__}: {exc}", file=sys.stderr)

    deduped = _dedupe(all_jobs)
    invalid = [(row["url"], errs) for row in deduped if (errs := validate_result(row))]
    if invalid:
        for url, errs in invalid[:20]:
            print(f"INVALID {url}: {'; '.join(errs)}", file=sys.stderr)
        deduped = [row for row in deduped if not validate_result(row)]
    payload = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_results": len(deduped),
        "sources_health": dict(sorted(health.items())),
        "results": deduped,
    }
    _atomic_write(OUT_PATH, payload)
    skipped = [k for k, v in health.items() if (v["error"] or "").startswith("RobotsDisallowed")]
    failed = [k for k, v in health.items() if not v["ok"] and k not in skipped]
    zero = [k for k, v in health.items() if v["ok"] and v["count"] == 0]
    print(f"\nSaved {len(deduped)} unique jobs to {OUT_PATH}")
    print(f"Sources: {len(health)} total, {len(health) - len(failed) - len(skipped)} ok, "
          f"{len(failed)} failed, {len(skipped)} skipped by robots.txt")
    if skipped:
        print(f"Skipped by robots.txt ({len(skipped)}): {', '.join(skipped)}")
    if invalid:
        print(f"Dropped {len(invalid)} rows failing CONTRACT.md §1 validation", file=sys.stderr)
    if failed:
        print(f"Failed sources ({len(failed)}): {', '.join(failed)}", file=sys.stderr)
    if zero:
        print(f"Zero-hit sources ({len(zero)}): {', '.join(zero)}")
    return 0 if deduped else 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Optional weekend Firecrawl sweep for niche consulting sites & indexed LinkedIn jobs.

Targets employers without public JSON/RSS ATS feeds (Reddal, August Associates,
Valor Partners, Korkia, BCG, Bain, McKinsey) plus public site:linkedin.com/jobs/view
Finland internship listings, then deduplicates via tools/scrape_state.py.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRAPE_STATE = ROOT / "tools" / "scrape_state.py"

WEEKEND_QUERIES: list[tuple[str, str]] = [
    (
        "consulting-boutique",
        '("Reddal" OR "August Associates" OR "Valor Partners" OR "Korkia" OR "Nordic Healthcare Group") '
        '("Trainee" OR "Intern" OR "Analyst") ("Helsinki" OR "Espoo" OR "Tampere")',
    ),
    (
        "consulting-mbb-big4",
        '("BCG" OR "Bain" OR "McKinsey" OR "Deloitte" OR "PwC" OR "EY" OR "KPMG") '
        '("Trainee" OR "Intern" OR "Kesätyö") ("Helsinki" OR "Espoo" OR "Tampere") 2027',
    ),
    (
        "linkedin-index",
        'site:linkedin.com/jobs/view ("Intern" OR "Trainee" OR "Founder\'s Associate" OR "Analyst") '
        '("Helsinki" OR "Espoo" OR "Tampere" OR "Finland")',
    ),
    (
        "atalent-oikotie",
        '(site:atalent.fi OR site:tyopaikat.oikotie.fi) ("trainee" OR "kesätyö" OR "analyst" OR "tuotantotalous") '
        '(Helsinki OR Espoo OR Tampere)',
    ),
]


def run_firecrawl_search(query: str, limit: int = 8) -> list[dict]:
    fc = shutil.which("firecrawl") or "/opt/homebrew/bin/firecrawl"
    if not Path(fc).exists():
        raise FileNotFoundError("firecrawl CLI not found; install firecrawl-cli first")
    proc = subprocess.run(
        [fc, "search", query, "--limit", str(limit), "--json"],
        capture_output=True,
        text=True,
        timeout=45,
    )
    if proc.returncode != 0:
        print(f"firecrawl warning ({proc.returncode}): {proc.stderr.strip()[:200]}", file=sys.stderr)
        return []
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return []
    return (data.get("data") or {}).get("web") or []


def main() -> int:
    ap = argparse.ArgumentParser(description="Weekend Firecrawl sweep for niche consulting & LinkedIn index.")
    ap.add_argument("--limit", type=int, default=8, help="Hits per query")
    ap.add_argument("--store", action="store_true", help="Write deduplicated hits to seen_jobs.json")
    args = ap.parse_args()

    today = date.today().isoformat()
    candidates: list[dict] = []
    for tag, q in WEEKEND_QUERIES:
        hits = run_firecrawl_search(q, limit=args.limit)
        print(f"{tag:22s} -> {len(hits)} web hits")
        for h in hits:
            url = (h.get("url") or "").strip()
            title = (h.get("title") or "").strip()
            if not url or not title:
                continue
            candidates.append(
                {
                    "title": title[:160],
                    "company": None,
                    "url": url,
                    "location": "Finland",
                    "first_seen": today,
                    "posted_date": None,
                    "deadline": None,
                    "employment_type": None,
                    "fit": "medium",
                    "status": "new",
                    "portal": f"firecrawl-{tag}",
                    "source": "websearch",
                }
            )

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tmp:
        json.dump(candidates, tmp, indent=2, ensure_ascii=False)
        tmp_path = Path(tmp.name)

    try:
        cmd = "store" if args.store else "candidates"
        res = subprocess.run([sys.executable, str(SCRAPE_STATE), cmd, "--results", str(tmp_path)], text=True)
        return res.returncode
    finally:
        tmp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())

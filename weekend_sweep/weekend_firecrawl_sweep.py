#!/usr/bin/env python3
"""Optional weekend Firecrawl sweep for niche consulting sites, indexed LinkedIn jobs and Duunitori.

Targets employers without public JSON/RSS ATS feeds (Reddal, August Associates,
Valor Partners, Korkia, BCG, Bain, McKinsey) plus public site:linkedin.com/jobs/view
Finland internship listings, then deduplicates via tools/scrape_state.py when present.

Duunitori: its robots.txt disallows all generic crawlers, so the nightly scraper skips
it. This sweep only reads *search-engine index results* (``firecrawl search`` without
``--scrape``) — it never fetches duunitori.fi pages. Hits whose snippet says the ad has
closed are dropped, and Google ``/goto`` redirect URLs are discarded rather than resolved.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scrapers.finnish_boards import parse_finnish_posted  # noqa: E402
from scrapers.models import clean_ws  # noqa: E402

SCRAPE_STATE = ROOT / "tools" / "scrape_state.py"
DEFAULT_OUT = ROOT / "data" / "weekend_jobs.json"
DEFAULT_QUERIES_FILE = Path(__file__).resolve().parent / "queries.json"
CONTRACT_KEYS = (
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

_DUUNI_AREA = "(Helsinki OR Espoo OR Tampere OR Vantaa)"
DUUNITORI_QUERIES: list[tuple[str, str]] = [
    ("duunitori-trainee", f"site:duunitori.fi/tyopaikat/tyo trainee {_DUUNI_AREA}"),
    ("duunitori-kesatyo", f"site:duunitori.fi/tyopaikat/tyo kesätyö 2027 {_DUUNI_AREA}"),
    ("duunitori-harjoittelu", f"site:duunitori.fi/tyopaikat/tyo (harjoittelija OR harjoittelu) {_DUUNI_AREA}"),
    ("duunitori-analyst", f"site:duunitori.fi/tyopaikat/tyo (analyst OR analyytikko) {_DUUNI_AREA}"),
    ("duunitori-tuta", f"site:duunitori.fi/tyopaikat/tyo (tuotantotalous OR \"business development\") {_DUUNI_AREA}"),
    ("duunitori-intern", "site:duunitori.fi/tyopaikat/tyo intern Helsinki"),
]

DUUNITORI_URL_RE = re.compile(r"^https://duunitori\.fi/tyopaikat/tyo/[a-z0-9][a-z0-9-]*/?$")
DUUNITORI_CLOSED_RE = re.compile(
    r"haku tähän avoimeen työpaikkaan on päättynyt|\(päättynyt\b|hakuaika on päättynyt",
    re.IGNORECASE,
)
_AVOIN_RE = re.compile(r"Avoin työpaikka:\s*(?P<body>.+?)\.\s+Duunitorilla", re.IGNORECASE)
_DEADLINE_RE = re.compile(r"(?:haku päättyy|hae viimeistään|päättyy)\s+(\d{1,2})\.(\d{1,2})\.(\d{4})?", re.IGNORECASE)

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


def run_firecrawl_search(query: str, limit: int = 8, tbs: str | None = None, highlights: bool = True) -> list[dict]:
    """Web search only (never ``--scrape``): returns search-index title/url/snippet hits."""
    fc = shutil.which("firecrawl") or "/opt/homebrew/bin/firecrawl"
    if not Path(fc).exists():
        raise FileNotFoundError("firecrawl CLI not found; install firecrawl-cli first")
    cmd = [fc, "search", query, "--limit", str(limit), "--json"]
    if tbs:
        cmd += ["--tbs", tbs]
    if not highlights:
        cmd.append("--no-highlights")
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=90,
    )
    if proc.returncode != 0:
        print(f"firecrawl warning ({proc.returncode}): {proc.stderr.strip()[:200]}", file=sys.stderr)
        return []
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return []
    return (data.get("data") or {}).get("web") or []


def _future_date(day: int, month: int, year: int | None, today: date) -> str | None:
    """Deadline without a year: this year, or next year if that date already passed."""
    for y in ([year] if year else [today.year, today.year + 1]):
        try:
            d = date(y, month, day)
        except ValueError:
            continue
        if year or d >= today:
            return d.isoformat()
    return None


def parse_duunitori_hit(hit: dict, today: date | None = None) -> dict | None:
    """Turn one search-index hit into a CONTRACT.md §1 row, or ``None`` if unusable/closed."""
    today = today or date.today()
    url = (hit.get("url") or "").strip().split("?")[0].split("#")[0]
    if not DUUNITORI_URL_RE.match(url):
        return None  # includes google.com/goto redirects, listing pages, company pages
    raw_title = clean_ws(hit.get("title"))
    desc = clean_ws(hit.get("description"))
    if not raw_title or DUUNITORI_CLOSED_RE.search(desc) or DUUNITORI_CLOSED_RE.search(raw_title):
        return None

    title, company, location = raw_title, None, None
    title = re.sub(r"\s*-\s*(Työpaikat|Duunitori(\.fi)?)\s*$", "", title, flags=re.IGNORECASE)
    avoin = _AVOIN_RE.search(desc)
    if avoin:
        # "Avoin työpaikka: <title> - <company>, <city>. Duunitorilla ..."
        body = avoin.group("body")
        head, _, city = body.rpartition(", ")
        if head and city and len(city) <= 40:
            location = city
            body = head
        t, sep, comp = body.rpartition(" - ")
        if sep:
            title, company = t, comp
        else:
            title = body
    elif " - " in title and not title.endswith("..."):
        t, _, comp = title.rpartition(" - ")
        title, company = t, comp
    title = re.sub(r"\s*(\.\.\.|…)\s*$", "", title).strip().rstrip(".").strip()
    if company:
        company = re.sub(r"\s*(\.\.\.|…)\s*$", "", company).strip() or None
    if not title:
        return None

    posted = None
    m = re.search(r"Julkaistu\s+[^.]*?\d{1,2}\.\d{1,2}\.(?:\d{4})?", desc, re.IGNORECASE)
    if m:
        posted = parse_finnish_posted(m.group(0), today)
    deadline = None
    m = _DEADLINE_RE.search(desc)
    if m:
        deadline = _future_date(int(m.group(1)), int(m.group(2)), int(m.group(3)) if m.group(3) else None, today)

    return {
        "title": title[:160],
        "company": company,
        "url": url,
        "location": location or "Finland",
        "posted_date": posted,
        "deadline": deadline,
        "employment_type": None,
        "portal": "duunitori",
        "source": "websearch",
        "description_snippet": desc[:600] or None,
    }


def load_queries(path: Path = DEFAULT_QUERIES_FILE) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Load (duunitori_queries, weekend_queries) from JSON, falling back to built-ins."""
    if not path.is_file():
        return list(DUUNITORI_QUERIES), list(WEEKEND_QUERIES)
    data = json.loads(path.read_text(encoding="utf-8"))
    duuni = [(item["tag"], item["query"]) for item in data.get("duunitori", [])]
    wknd = [(item["tag"], item["query"]) for item in data.get("weekend", [])]
    return (duuni or list(DUUNITORI_QUERIES)), (wknd or list(WEEKEND_QUERIES))


def sweep_duunitori(
    limit: int,
    tbs: str | None,
    queries: list[tuple[str, str]] | None = None,
) -> list[dict]:
    rows: list[dict] = []
    seen: set[str] = set()
    for tag, q in (queries or DUUNITORI_QUERIES):
        hits = run_firecrawl_search(q, limit=limit, tbs=tbs, highlights=False)
        kept = 0
        for h in hits:
            row = parse_duunitori_hit(h)
            if row and row["url"] not in seen:
                seen.add(row["url"])
                rows.append(row)
                kept += 1
        print(f"{tag:22s} -> {len(hits)} web hits, {kept} open duunitori ads kept")
    return rows


def _write_feed(path: Path, rows: list[dict]) -> None:
    from datetime import datetime, timezone

    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_results": len(rows),
        "sources_health": {},
        "results": [{k: r.get(k) for k in CONTRACT_KEYS} for r in rows],
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Weekend Firecrawl sweep for niche consulting, LinkedIn index & Duunitori.")
    ap.add_argument("--limit", type=int, default=8, help="Hits per query")
    ap.add_argument("--only", choices=("all", "weekend", "duunitori"), default="all", help="Which query groups to run")
    ap.add_argument("--tbs", default="qdr:m", help="Search recency filter for Duunitori queries ('' to disable)")
    ap.add_argument("--queries-file", type=Path, default=DEFAULT_QUERIES_FILE, help="JSON query config path")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Write CONTRACT.md §1 feed JSON here")
    ap.add_argument("--store", action="store_true", help="Write deduplicated hits to seen_jobs.json")
    ap.add_argument("--dry-run", action="store_true", help="Print firecrawl search commands without executing")
    args = ap.parse_args(argv)

    duuni_queries, wknd_queries = load_queries(args.queries_file)
    if args.dry_run:
        if args.only in ("all", "duunitori"):
            for tag, q in duuni_queries:
                print(f"[DRY-RUN] {tag:22s}: firecrawl search {q!r} --limit {max(args.limit, 10)} --no-highlights")
        if args.only in ("all", "weekend"):
            for tag, q in wknd_queries:
                print(f"[DRY-RUN] {tag:22s}: firecrawl search {q!r} --limit {args.limit}")
        return 0

    today = date.today().isoformat()
    candidates: list[dict] = []
    seen_urls: set[str] = set()
    if args.only in ("all", "duunitori"):
        for row in sweep_duunitori(limit=max(args.limit, 10), tbs=args.tbs or None, queries=duuni_queries):
            seen_urls.add(row["url"].rstrip("/").lower())
            candidates.append({**row, "first_seen": today, "fit": "medium", "status": "new"})
    weekend_queries = wknd_queries if args.only in ("all", "weekend") else []
    for tag, q in weekend_queries:
        hits = run_firecrawl_search(q, limit=args.limit)
        print(f"{tag:22s} -> {len(hits)} web hits")
        for h in hits:
            url = (h.get("url") or "").strip()
            title = (h.get("title") or "").strip()
            norm_url = url.rstrip("/").lower()
            if not url or not title or norm_url in seen_urls:
                continue
            seen_urls.add(norm_url)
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
                    "description_snippet": clean_ws(h.get("description"))[:600] or None,
                }
            )

    if args.out:
        _write_feed(args.out, candidates)
        print(f"Wrote {len(candidates)} rows to {args.out}")
    if not SCRAPE_STATE.exists():
        label = SCRAPE_STATE.relative_to(ROOT) if SCRAPE_STATE.is_relative_to(ROOT) else SCRAPE_STATE
        print(f"{label} not found; skipping seen-jobs dedupe (feed file written).")
        return 0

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

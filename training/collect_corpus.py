"""Boat-VM friendly, resumable, sharded corpus collector (CONTRACT.md sections 1 -> 2).

Fetches full public job-posting pages and writes cleaned CONTRACT section 2 JSONL
rows.  Politeness is non-negotiable: every HTML request goes through
``make_client(respect_robots=True)`` (RFC 9309, 429/5xx backoff) plus a per-host
minimum interval (``--rps``).  401/403/404/410 and login walls are recorded as
skipped, never bypassed; no headless browsers.  Hosts whose robots.txt disallows
us (duunitori.fi at the time of writing) are skipped by the robots check itself,
so collection resumes automatically if their policy changes.

Body priority: JSON-LD ``JobPosting.description`` > main page content > feed
``description_snippet`` (only when >= 200 chars) > skipped as ``no_body``.

Boat launch example (shard 3 of 20 VMs, everything else identical)::

    uv run python training/collect_corpus.py \\
        --from-feed data/latest_jobs.json --paginate-boards \\
        --shard-index 3 --num-shards 20 --rps 2.0 --resume \\
        --out shards/corpus_shard_03.jsonl

    # then: python training/clean_corpus.py merge shards/corpus_shard_*.jsonl --out corpus_merged.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import html as html_lib
import json
import logging
import re
import sys
import threading
import time
from collections import Counter
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Callable, Iterable
from urllib.parse import parse_qsl, quote_plus, urlencode, urlsplit, urlunsplit

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # allow `python training/collect_corpus.py`
    sys.path.insert(0, str(ROOT))

import httpx  # noqa: E402
from bs4 import BeautifulSoup  # noqa: E402

from scrapers import finnish_boards as fb  # noqa: E402
from scrapers.models import PoliteClient, RobotsDisallowed, clean_ws, make_client, to_iso_date  # noqa: E402
from training import clean_corpus as cc  # noqa: E402

log = logging.getLogger("collect_corpus")

MIN_BODY_CHARS = 200
SKIP_STATUSES = frozenset({401, 403, 404, 410})
LOGIN_PATH_RE = re.compile(r"/(?:log-?in|sign-?in|signin|sso|auth|authenticate|kirjaudu|session)(?:[/?#.]|$)", re.I)

# Broad categories on purpose: early-career *and* senior / Swedish / unrelated
# postings, so the distilled model also sees sharp negatives.
BOARD_TERMS = [
    # business / consulting
    "business", "liiketoiminta", "consultant", "konsultti", "trainee", "harjoittelija", "kesätyö",
    # engineering / IT / manufacturing
    "engineer", "insinööri", "software developer", "ohjelmistokehittäjä", "data analyst", "IT",
    "tuotanto", "manufacturing", "asentaja", "kunnossapito",
    # finance / sales / operations / logistics / HR / healthcare
    "finance", "talous", "controller", "sales", "myynti", "account manager", "operations",
    "logistiikka", "varasto", "kuljettaja", "HR", "rekrytointi", "sairaanhoitaja", "hoitaja", "lähihoitaja",
    # Swedish / senior terms
    "ingenjör", "säljare", "ekonomi", "chef", "senior manager", "director", "päällikkö", "asiantuntija",
]


# --------------------------------------------------------------------------- URL / sharding


def normalize_url(url: str) -> str:
    """Canonical URL for de-duplication, sharding and checkpoints (drops fragment + utm_* params)."""
    parts = urlsplit(url.strip())
    query = urlencode([(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True)
                       if not k.lower().startswith("utm_") and k.lower() not in {"fbclid", "gclid"}])
    path = parts.path if parts.path == "/" else parts.path.rstrip("/")
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, query, ""))


def shard_of(url: str, num_shards: int) -> int:
    digest = hashlib.sha256(normalize_url(url).encode("utf-8")).hexdigest()
    return int(digest[:12], 16) % num_shards


def in_shard(url: str, shard_index: int, num_shards: int) -> bool:
    return shard_of(url, num_shards) == shard_index


def validate_shard_args(shard_index: int, num_shards: int) -> None:
    if num_shards < 1:
        raise ValueError(f"--num-shards must be >= 1, got {num_shards}")
    if not 0 <= shard_index < num_shards:
        raise ValueError(f"--shard-index must satisfy 0 <= K < N, got K={shard_index} N={num_shards}")


# --------------------------------------------------------------------------- candidates


@dataclass
class Candidate:
    url: str
    title: str | None = None
    company: str | None = None
    location: str | None = None
    portal: str | None = None
    posted_date: str | None = None
    deadline: str | None = None
    snippet: str | None = None


def candidates_from_feed(path: str) -> list[Candidate]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out = []
    for r in data.get("results", []):
        if not r.get("url"):
            continue
        out.append(Candidate(r["url"], r.get("title"), r.get("company"), r.get("location"), r.get("portal"),
                             r.get("posted_date"), r.get("deadline"), r.get("description_snippet")))
    return out


def dedupe_candidates(cands: Iterable[Candidate]) -> list[Candidate]:
    seen: dict[str, Candidate] = {}
    for c in cands:
        seen.setdefault(normalize_url(c.url), c)
    return list(seen.values())


def order_candidates(cands: list[Candidate]) -> list[Candidate]:
    """Deterministic pseudo-random order (spreads portals/hosts, stable across machines)."""
    return sorted(cands, key=lambda c: hashlib.sha256(normalize_url(c.url).encode()).hexdigest())


def candidate_from_listing(job: Any) -> Candidate:
    return Candidate(job.url, job.title, job.company, job.location, job.portal, job.posted_date,
                     job.deadline, job.description_snippet)


# --------------------------------------------------------------------------- fetching


class Fetcher:
    """Polite GET: robots.txt via PoliteClient + per-host minimum interval (thread-safe)."""

    def __init__(self, client: PoliteClient, rps: float = 2.0,
                 clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep):
        self.client = client
        self.interval = 1.0 / rps if rps > 0 else 0.0
        self._clock, self._sleep = clock, sleep
        self._next: dict[str, float] = {}
        self._lock = threading.Lock()

    def _wait(self, host: str) -> None:
        with self._lock:
            now = self._clock()
            start = max(now, self._next.get(host, 0.0))
            self._next[host] = start + self.interval
        if start > now:
            self._sleep(start - now)

    def get(self, url: str) -> httpx.Response:
        self.client.check_robots(url)  # raises RobotsDisallowed before any throttling/fetch
        self._wait(urlsplit(url).netloc)
        return self.client.get(url)


def board_listing_urls(max_pages: int, terms: list[str]) -> Iterable[tuple[str, str, int, str]]:
    """Yield (board, term, page, url) for every paginated search page."""
    for term in terms:
        q = quote_plus(term)
        for page in range(max_pages):
            yield ("duunitori", term, page, f"https://duunitori.fi/tyopaikat?haku={q}&sivu={page + 1}")
            yield ("jobly", term, page, f"https://www.jobly.fi/tyopaikat?search={q}&page={page}")
            yield ("thehub", term, page, f"https://thehub.io/jobs?countryCode=FI&search={q}&page={page + 1}")


LISTING_PARSERS: dict[str, Callable[[str], list[Any]]] = {
    "duunitori": fb.parse_duunitori_page,
    "jobly": fb.parse_jobly_page,
    "thehub": fb.parse_thehub_listing,
}


def collect_board_candidates(fetcher: Fetcher, stats: "Stats", max_pages: int = 5,
                             terms: list[str] | None = None) -> list[Candidate]:
    """Paginate board search pages; a board stops after robots denial or a page without new URLs."""
    found: dict[str, Candidate] = {}
    dead_boards: set[str] = set()
    last_new: dict[tuple[str, str], bool] = {}
    for board, term, page, url in board_listing_urls(max_pages, terms or BOARD_TERMS):
        if board in dead_boards or (page > 0 and not last_new.get((board, term), True)):
            continue
        try:
            resp = fetcher.get(url)
        except RobotsDisallowed:
            host = urlsplit(url).netloc
            stats.robots_hosts.add(host)
            dead_boards.add(board)
            log.warning("SKIPPED %s listing: robots.txt disallows %s", board, url)
            continue
        except httpx.HTTPError as exc:
            log.warning("listing %s failed: %s", url, exc)
            stats.listing_errors += 1
            last_new[(board, term)] = False
            continue
        if resp.status_code >= 400:
            log.warning("listing %s -> HTTP %s", url, resp.status_code)
            stats.listing_errors += 1
            last_new[(board, term)] = False
            continue
        new = 0
        for job in LISTING_PARSERS[board](resp.text):
            key = normalize_url(job.url)
            if key not in found:
                found[key] = candidate_from_listing(job)
                new += 1
        last_new[(board, term)] = new > 0
        log.info("listing %s term=%r page=%d -> %d new", board, term, page, new)
    # Boards without search pagination: Academic Work (single list page) and Atalent (sitemap).
    for name, url, parse in (
        ("academicwork", "https://www.academicwork.fi/avoimet-tyopaikat", fb.parse_academicwork_page),
        ("atalent", fb.ATALENT_SITEMAP, None),
    ):
        try:
            resp = fetcher.get(url)
        except RobotsDisallowed:
            stats.robots_hosts.add(urlsplit(url).netloc)
            log.warning("SKIPPED %s listing: robots.txt disallows %s", name, url)
            continue
        except httpx.HTTPError as exc:
            log.warning("listing %s failed: %s", url, exc)
            stats.listing_errors += 1
            continue
        if resp.status_code >= 400:
            stats.listing_errors += 1
            continue
        if parse:
            items = [candidate_from_listing(j) for j in parse(resp.text)]
        else:
            items = [Candidate(u, portal="atalent") for u in fb.parse_atalent_sitemap(resp.text)]
        for c in items:
            found.setdefault(normalize_url(c.url), c)
    return list(found.values())


# --------------------------------------------------------------------------- extraction


def _jsonld_body(posting: dict[str, Any]) -> str:
    desc = posting.get("description")
    if not isinstance(desc, str) or not desc.strip():
        return ""
    if "<" not in desc and "&lt;" in desc:  # entity-escaped HTML
        desc = html_lib.unescape(desc)
    return cc.html_to_clean_text(desc)


def _unesc(value: str | None) -> str | None:
    """Board listings sometimes leak HTML entities (``&amp;``) into titles."""
    return clean_ws(html_lib.unescape(value)) or None if value else None


def _meta_title(soup: BeautifulSoup) -> str | None:
    h1 = soup.find("h1")
    if h1 and clean_ws(h1.get_text(" ")):
        return clean_ws(h1.get_text(" "))
    og = soup.find("meta", attrs={"property": "og:title"})
    if og and og.get("content"):
        return clean_ws(og["content"])
    if soup.title and soup.title.string:
        return clean_ws(soup.title.string)
    return None


def looks_like_login_wall(final_url: str, html: str) -> bool:
    if LOGIN_PATH_RE.search(urlsplit(final_url).path):
        return True
    soup = BeautifulSoup(html, "lxml")
    return bool(soup.find("input", attrs={"type": "password"})) and len(cc.html_to_clean_text(html)) < 600


def extract_posting(cand: Candidate, html: str, today: date | None = None) -> tuple[dict[str, Any] | None, str]:
    """Return (row, "ok") or (None, skip_reason) for a fetched page."""
    posting = fb._jsonld_jobposting(html)
    body = _jsonld_body(posting) if posting else ""
    source = "jsonld"
    if len(body) < MIN_BODY_CHARS:
        body = cc.html_to_clean_text(html, main_only=True)
        source = "html"
    if len(body) < MIN_BODY_CHARS:
        snippet = cc.normalize_text(cand.snippet or "")
        if len(snippet) >= MIN_BODY_CHARS:
            body, source = snippet, "snippet"
        else:
            return None, "no_body"
    listing_title = _unesc(cand.title)
    if listing_title and len(listing_title) < 4:  # truncated listing parse (seen on jobly): use the page's own title
        listing_title = None
    soup = BeautifulSoup(html, "lxml") if (not listing_title or source == "html") else None
    title = listing_title or _unesc((posting or {}).get("title")) or (_meta_title(soup) if soup else None)
    if not title:
        return None, "no_title"
    company = _unesc(cand.company) or (fb._jsonld_company(posting) if posting else None)
    location = _unesc(cand.location) or (fb._jsonld_locations(posting) if posting else None)
    posted = cand.posted_date or (to_iso_date(posting.get("datePosted")) if posting else None)
    deadline = (cand.deadline or cc.extract_deadline(body, today)
                or (to_iso_date(posting.get("validThrough")) if posting else None))
    portal = cand.portal or urlsplit(cand.url).netloc
    row = cc.build_corpus_row(title=title, company=company, location=location, portal=portal,
                              url=cand.url, posted_date=posted, deadline=deadline, body=body)
    return row, "ok"


# --------------------------------------------------------------------------- checkpoint + stats


class Stats:
    def __init__(self) -> None:
        self.counts: Counter[tuple[str, str]] = Counter()
        self.robots_hosts: set[str] = set()
        self.listing_errors = 0

    def add(self, status: str, reason: str) -> None:
        self.counts[(status, reason)] += 1

    def summary(self) -> str:
        lines = ["== collect_corpus summary =="]
        by_status = Counter()
        for (st, _), n in self.counts.items():
            by_status[st] += n
        lines.append("totals: " + ", ".join(f"{s}={by_status.get(s, 0)}" for s in ("ok", "skipped", "error")))
        for (st, reason), n in sorted(self.counts.items()):
            if st != "ok":
                lines.append(f"  {st}: {reason} = {n}")
        if self.listing_errors:
            lines.append(f"listing page errors: {self.listing_errors}")
        lines.append("robots-skipped hosts: " + (", ".join(sorted(self.robots_hosts)) or "none"))
        return "\n".join(lines)


class Checkpoint:
    """Append-only JSONL: {"url", "status", "reason"}; last record per URL wins."""

    def __init__(self, path: Path, resume: bool):
        self.path = path
        self.records: dict[str, dict[str, str]] = {}
        path.parent.mkdir(parents=True, exist_ok=True)
        if resume and path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    rec = json.loads(line)
                    self.records[rec["url"]] = rec
                except (ValueError, KeyError, TypeError):
                    continue
        self._fh = open(path, "a" if resume else "w", encoding="utf-8")

    def done(self, url: str, retry_errors: bool = False) -> bool:
        rec = self.records.get(normalize_url(url))
        return rec is not None and not (retry_errors and rec["status"] == "error")

    def record(self, url: str, status: str, reason: str) -> None:
        rec = {"url": normalize_url(url), "status": status, "reason": reason}
        self.records[rec["url"]] = rec
        self._fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


# --------------------------------------------------------------------------- main loop


def process_candidate(cand: Candidate, fetcher: Fetcher, stats: Stats,
                      today: date | None = None) -> tuple[str, str, dict[str, Any] | None]:
    """Fetch + extract one candidate -> (status, reason, row)."""
    try:
        resp = fetcher.get(cand.url)
    except RobotsDisallowed:
        stats.robots_hosts.add(urlsplit(cand.url).netloc)
        return "skipped", "robots", None
    except httpx.HTTPError as exc:
        return "error", f"transport:{type(exc).__name__}", None
    if resp.status_code in SKIP_STATUSES:
        return "skipped", f"http_{resp.status_code}", None
    if resp.status_code >= 400:
        return "error", f"http_{resp.status_code}", None
    ctype = resp.headers.get("content-type", "text/html").lower()
    if re.search(r"pdf|json|image/|octet-stream|zip|msword|officedocument", ctype):
        return "skipped", "not_html", None
    if looks_like_login_wall(str(resp.url), resp.text):
        return "skipped", "login_wall", None
    try:
        row, reason = extract_posting(cand, resp.text, today)
    except Exception as exc:  # noqa: BLE001 - one bad page must not kill a Boat run
        return "error", f"extract:{type(exc).__name__}", None
    if row is None:
        return "skipped", reason, None
    errs = cc.validate_corpus_row(row)
    if errs:
        return "skipped", "invalid_row", None
    return "ok", "ok", row


def existing_doc_ids(out: Path) -> set[str]:
    ids: set[str] = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            try:
                ids.add(json.loads(line)["doc_id"])
            except (ValueError, KeyError, TypeError):
                continue
    return ids


def run(candidates: list[Candidate], out: Path, checkpoint_path: Path, fetcher: Fetcher, *, shard_index: int = 0,
        num_shards: int = 1, resume: bool = False, limit: int | None = None, retry_errors: bool = False,
        stats: Stats | None = None, today: date | None = None) -> Stats:
    validate_shard_args(shard_index, num_shards)
    stats = stats or Stats()
    mine = order_candidates([c for c in dedupe_candidates(candidates) if in_shard(c.url, shard_index, num_shards)])
    log.info("%d candidates in shard %d/%d", len(mine), shard_index, num_shards)
    out.parent.mkdir(parents=True, exist_ok=True)
    ckpt = Checkpoint(checkpoint_path, resume)
    seen_ids = existing_doc_ids(out) if resume else set()
    emitted = 0
    try:
        with open(out, "a" if resume else "w", encoding="utf-8") as fh:
            for cand in mine:
                if limit is not None and emitted >= limit:
                    break
                if ckpt.done(cand.url, retry_errors):
                    stats.add("resumed", "already_in_checkpoint")
                    continue
                status, reason, row = process_candidate(cand, fetcher, stats, today)
                if row is not None and row["doc_id"] in seen_ids:
                    status, reason, row = "skipped", "duplicate", None
                if row is not None:
                    seen_ids.add(row["doc_id"])
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fh.flush()
                    emitted += 1
                ckpt.record(cand.url, status, reason)
                stats.add(status, reason)
                log.info("%s %s (%s)", status, cand.url, reason)
    finally:
        ckpt.close()
    return stats


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Collect full public job-posting bodies into CONTRACT section 2 JSONL "
                    "(polite: robots.txt, per-host rate limit, no bypass).",
        epilog="Example: python training/collect_corpus.py --from-feed data/latest_jobs.json "
               "--paginate-boards --shard-index 3 --num-shards 20 --resume --out shards/corpus_shard_03.jsonl",
    )
    ap.add_argument("--from-feed", metavar="PATH", help="fetch the full page for every result URL in a feed JSON")
    ap.add_argument("--paginate-boards", action="store_true",
                    help="paginate Finnish board search pages over broad categories, then fetch detail pages")
    ap.add_argument("--max-pages", type=int, default=5, help="max pages per board search term (default 5)")
    ap.add_argument("--shard-index", type=int, default=0, metavar="K", help="this worker's shard, 0 <= K < N")
    ap.add_argument("--num-shards", type=int, default=1, metavar="N", help="total shards (default 1)")
    ap.add_argument("--rps", type=float, default=2.0, help="max requests/second per host (default 2.0)")
    ap.add_argument("--limit", type=int, default=None, help="stop after emitting this many documents")
    ap.add_argument("--out", default="corpus.jsonl", help="output JSONL (default corpus.jsonl)")
    ap.add_argument("--checkpoint", default=None, help="checkpoint JSONL (default <out>.checkpoint.jsonl)")
    ap.add_argument("--resume", action="store_true",
                    help="skip URLs already in the checkpoint and append to --out instead of overwriting")
    ap.add_argument("--retry-errors", action="store_true", help="with --resume, retry URLs recorded as 'error'")
    ap.add_argument("-v", "--verbose", action="store_true")
    return ap


def main(argv: list[str] | None = None, client: PoliteClient | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(message)s")
    if not args.from_feed and not args.paginate_boards:
        print("error: give --from-feed and/or --paginate-boards", file=sys.stderr)
        return 2
    try:
        validate_shard_args(args.shard_index, args.num_shards)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    out = Path(args.out)
    ckpt_path = Path(args.checkpoint) if args.checkpoint else out.with_name(out.name + ".checkpoint.jsonl")
    own_client = client is None
    client = client or make_client(respect_robots=True, timeout=20.0)
    stats = Stats()
    try:
        fetcher = Fetcher(client, rps=args.rps)
        cands: list[Candidate] = []
        if args.from_feed:
            cands += candidates_from_feed(args.from_feed)
        if args.paginate_boards:
            cands += collect_board_candidates(fetcher, stats, max_pages=args.max_pages)
        run(cands, out, ckpt_path, fetcher, shard_index=args.shard_index, num_shards=args.num_shards,
            resume=args.resume, limit=args.limit, retry_errors=args.retry_errors, stats=stats)
    finally:
        if own_client:
            client.close()
    print(stats.summary())
    print(f"output: {out}  checkpoint: {ckpt_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Deterministic Finnish & Nordic public job board scrapers.

Every board is split into pure parsers (``parse_*``; HTML in, ``JobListing`` out,
unit-tested offline against fixtures) and a thin ``fetch_*`` that does the HTTP.
All fetchers use the robots.txt-respecting client, fetch sequentially and pause
briefly between requests.
"""

from __future__ import annotations

import json
import re
import time
from datetime import date, timedelta
from typing import Any, Callable
from urllib.parse import quote_plus, urljoin

from bs4 import BeautifulSoup

from .models import JobListing, clean_ws, make_client, to_iso_date

REQUEST_PAUSE_S = 0.5
SNIPPET_MAX = 600

DUUNITORI_QUERIES = [
    ("trainee", "Helsinki;Espoo;Tampere"),
    ("kesätyö", "Helsinki;Espoo;Tampere"),
    ("tuotantotalous", "Helsinki;Espoo;Tampere"),
    ("analyst", "Helsinki;Espoo;Tampere"),
    ("consulting intern", "Helsinki;Espoo;Tampere"),
    ("business development", "Helsinki;Espoo;Tampere"),
]

JOBLY_QUERIES = [
    "trainee",
    "kesätyö",
    "analyst",
    "tuotantotalous",
    "harjoittelija",
]
JOBLY_PAGES = 2

THEHUB_QUERIES = [
    "intern",
    "trainee",
    "associate",
    "analyst",
    "growth",
]
THEHUB_MAX_DETAIL_PAGES = 80

ATALENT_SITEMAP = "https://atalent.fi/api/sitemap.xml"
ATALENT_MAX_PAGES = 120


# --------------------------------------------------------------------------- helpers
def _pause() -> None:
    time.sleep(REQUEST_PAUSE_S)


def _plain_text(html_or_text: str | None, limit: int = SNIPPET_MAX) -> str | None:
    if not html_or_text:
        return None
    text = BeautifulSoup(html_or_text, "lxml").get_text(" ")
    text = clean_ws(text)
    return text[:limit] or None


def _employment(value: Any) -> str | None:
    """JSON-LD employmentType (str or list) -> 'full_time, permanent'."""
    if not value:
        return None
    items = value if isinstance(value, list) else [value]
    parts = [clean_ws(str(v)).lower() for v in items if clean_ws(str(v))]
    return ", ".join(parts) or None


def _jsonld_jobposting(html: str) -> dict[str, Any] | None:
    """First schema.org JobPosting object in any ld+json script of the page."""
    soup = BeautifulSoup(html, "lxml")
    for script in soup.find_all("script", type="application/ld+json"):
        raw = script.string or script.get_text()
        if not raw:
            continue
        try:
            data = json.loads(raw, strict=False)
        except ValueError:
            continue
        stack = data if isinstance(data, list) else [data]
        while stack:
            obj = stack.pop(0)
            if not isinstance(obj, dict):
                continue
            typ = obj.get("@type")
            if typ == "JobPosting" or (isinstance(typ, list) and "JobPosting" in typ):
                return obj
            graph = obj.get("@graph")
            if isinstance(graph, list):
                stack.extend(graph)
    return None


def _jsonld_locations(posting: dict[str, Any]) -> str | None:
    locs = posting.get("jobLocation")
    if not locs:
        return None
    if not isinstance(locs, list):
        locs = [locs]
    names: list[str] = []
    for loc in locs:
        addr = loc.get("address") if isinstance(loc, dict) else None
        if isinstance(addr, dict):
            name = clean_ws(addr.get("addressLocality") or addr.get("addressRegion") or "")
        else:
            name = clean_ws(addr) if isinstance(addr, str) else ""
        if name and name not in names:
            names.append(name)
    return ", ".join(names) or None


def _jsonld_company(posting: dict[str, Any]) -> str | None:
    org = posting.get("hiringOrganization")
    if isinstance(org, dict):
        return clean_ws(org.get("name")) or None
    if isinstance(org, str):
        return clean_ws(org) or None
    return None


# --------------------------------------------------------------------------- duunitori
_FI_REL_DAYS = {"tänään": 0, "eilen": 1}


def infer_dated_year(day: int, month: int, today: date) -> str | None:
    """Date given without year: current year, or previous year if it would be in the future."""
    for year in (today.year, today.year - 1):
        try:
            d = date(year, month, day)
        except ValueError:
            continue
        if d <= today:
            return d.isoformat()
    return None


def parse_finnish_posted(text: str | None, today: date | None = None) -> str | None:
    """'Julkaistu 4.12.' / 'Julkaistu 4.12.2026' / 'Julkaistu tänään' -> ISO date."""
    if not text:
        return None
    today = today or date.today()
    s = clean_ws(text).lower()
    full = to_iso_date(s)
    if full:
        return full
    m = re.search(r"\b(\d{1,2})\.\s?(\d{1,2})\.", s)
    if m:
        return infer_dated_year(int(m.group(1)), int(m.group(2)), today)
    for word, back in _FI_REL_DAYS.items():
        if word in s:
            return (today - timedelta(days=back)).isoformat()
    return None


def parse_duunitori_page(html: str, today: date | None = None) -> list[JobListing]:
    soup = BeautifulSoup(html, "lxml")
    seen: set[str] = set()
    jobs: list[JobListing] = []
    for card in soup.select(".job-box"):
        link_el = card.select_one("a.job-box__hover[href]")
        if not link_el:
            continue
        href = link_el.get("href", "")
        if not href.startswith("/tyopaikat/tyo/") or href.endswith("/lisaa_suosikkeihin"):
            continue
        full_url = urljoin("https://duunitori.fi", href)
        if full_url in seen:
            continue
        title_el = card.select_one("h3.job-box__title")
        title = clean_ws(title_el.get_text(" ")) if title_el else clean_ws(link_el.get_text(" "))
        if not title:
            continue
        seen.add(full_url)
        company = clean_ws(link_el.get("data-company")) or None
        if not company:
            logo = card.select_one("img[alt]")
            if logo:
                alt = clean_ws(logo.get("alt", ""))
                company = re.sub(r"\s+logo$", "", alt, flags=re.IGNORECASE) or None
        loc_el = card.select_one(".job-box__job-location")
        location = clean_ws(loc_el.get_text(" ")) if loc_el else None
        if location:
            location = re.sub(r"\s*[-–]\s*$", "", location).strip() or None
        date_el = card.select_one(".job-box__job-posted")
        posted = parse_finnish_posted(date_el.get_text(" ") if date_el else None, today)
        jobs.append(
            JobListing(
                title=title,
                company=company,
                url=full_url,
                location=location,
                posted_date=posted,
                deadline=None,
                employment_type=None,
                portal="duunitori",
                description_snippet=None,
            )
        )
    return jobs


def fetch_duunitori() -> list[JobListing]:
    # duunitori.fi robots.txt currently disallows generic crawlers; the polite
    # client raises RobotsDisallowed on the first request (reported as skipped).
    seen: set[str] = set()
    jobs: list[JobListing] = []
    with make_client(respect_robots=True) as client:
        for i, (query, area) in enumerate(DUUNITORI_QUERIES):
            if i:
                _pause()
            url = f"https://duunitori.fi/tyopaikat?haku={quote_plus(query)}&alue={quote_plus(area)}"
            resp = client.get(url)
            resp.raise_for_status()
            for job in parse_duunitori_page(resp.text):
                if job.url not in seen:
                    seen.add(job.url)
                    jobs.append(job)
    return jobs


# --------------------------------------------------------------------------- jobly
def parse_jobly_page(html: str) -> list[JobListing]:
    soup = BeautifulSoup(html, "lxml")
    seen: set[str] = set()
    jobs: list[JobListing] = []
    for article in soup.select("article.node-job"):
        link_el = article.select_one("h2.node__title a[href], h2 a[href], a.recruiter-job-link[href]")
        if not link_el:
            continue
        full_url = urljoin("https://www.jobly.fi", link_el["href"])
        if full_url in seen:
            continue
        title = clean_ws(link_el.get_text(" ")) or clean_ws(link_el.get("title"))
        if not title:
            continue
        seen.add(full_url)
        comp_el = article.select_one(".recruiter-company-profile-job-organization a, .recruiter-company-profile-job-organization")
        company = clean_ws(comp_el.get_text(" ")) if comp_el else None
        loc_el = article.select_one(".location")
        location = clean_ws(loc_el.get_text(" ")) if loc_el else None
        date_el = article.select_one(".description span.date, span.date")
        posted = to_iso_date(clean_ws(date_el.get_text(" ")).rstrip(",")) if date_el else None
        jobs.append(
            JobListing(
                title=title,
                company=company or None,
                url=full_url,
                location=location or "Finland",
                posted_date=posted,
                deadline=None,
                employment_type=None,
                portal="jobly",
                description_snippet=None,
            )
        )
    return jobs


def fetch_jobly() -> list[JobListing]:
    seen: set[str] = set()
    jobs: list[JobListing] = []
    first = True
    with make_client(respect_robots=True) as client:
        for query in JOBLY_QUERIES:
            for page in range(JOBLY_PAGES):
                if not first:
                    _pause()
                first = False
                url = f"https://www.jobly.fi/tyopaikat?search={quote_plus(query)}"
                if page:
                    url += f"&page={page}"
                resp = client.get(url)
                resp.raise_for_status()
                page_jobs = parse_jobly_page(resp.text)
                for job in page_jobs:
                    if job.url not in seen:
                        seen.add(job.url)
                        jobs.append(job)
                if not page_jobs:
                    break
    return jobs


# --------------------------------------------------------------------------- thehub
def parse_thehub_listing(html: str) -> list[JobListing]:
    """Cards of ``/jobs?...``: title, company, location, employment type, URL (no dates)."""
    soup = BeautifulSoup(html, "lxml")
    seen: set[str] = set()
    jobs: list[JobListing] = []
    for a in soup.select("a.card-job-find-list__link[href], a[href^='/jobs/']"):
        href = a.get("href", "")
        if not re.match(r"^/jobs/[a-f0-9]{16,}$", href):
            continue
        full_url = urljoin("https://thehub.io", href)
        if full_url in seen:
            continue
        card = a.find_parent(class_="card__content") or a.parent
        pos = card.select_one(".card-job-find-list__position") if card else None
        title = clean_ws(pos.get_text(" ")) if pos else ""
        if not title:
            continue
        spans = [clean_ws(s.get_text(" ")) for s in card.select(".bullet-inline-list span")]
        spans = [s for s in spans if s]
        seen.add(full_url)
        jobs.append(
            JobListing(
                title=title,
                company=spans[0] if spans else None,
                url=full_url,
                location=spans[1] if len(spans) > 1 else None,
                posted_date=None,
                deadline=None,
                employment_type=(spans[2].lower().replace("-", "_") if len(spans) > 2 else None),
                portal="thehub",
                description_snippet=None,
            )
        )
    return jobs


def parse_thehub_detail(html: str, base: JobListing) -> JobListing:
    """Enrich a listing card with the job page's JSON-LD JobPosting (dates, description)."""
    posting = _jsonld_jobposting(html)
    if not posting:
        return base
    return JobListing(
        title=clean_ws(posting.get("title")) or base.title,
        company=_jsonld_company(posting) or base.company,
        url=base.url,
        location=_jsonld_locations(posting) or base.location,
        posted_date=to_iso_date(posting.get("datePosted")) or base.posted_date,
        deadline=to_iso_date(posting.get("validThrough")) or base.deadline,
        employment_type=_employment(posting.get("employmentType")) or base.employment_type,
        portal="thehub",
        description_snippet=_plain_text(posting.get("description")) or base.description_snippet,
    )


def fetch_thehub() -> list[JobListing]:
    listing: dict[str, JobListing] = {}
    with make_client(respect_robots=True) as client:
        for i, query in enumerate(THEHUB_QUERIES):
            if i:
                _pause()
            url = f"https://thehub.io/jobs?countryCode=FI&search={quote_plus(query)}"
            resp = client.get(url)
            resp.raise_for_status()
            for job in parse_thehub_listing(resp.text):
                listing.setdefault(job.url, job)
        jobs: list[JobListing] = []
        for n, job in enumerate(listing.values()):
            if n >= THEHUB_MAX_DETAIL_PAGES:
                jobs.append(job)
                continue
            _pause()
            try:
                resp = client.get(job.url)
                resp.raise_for_status()
                jobs.append(parse_thehub_detail(resp.text, job))
            except Exception:  # noqa: BLE001 - keep the card data if the detail page fails
                jobs.append(job)
    return jobs


# --------------------------------------------------------------------------- academicwork
_REL_UNITS = [
    (r"(\d+)\s*(?:päivä|päivää)", 1),
    (r"(\d+)\s*(?:viikko|viikkoa)", 7),
    (r"(\d+)\s*(?:kuukausi|kuukautta)", 30),
]


def parse_relative_fi(text: str | None, today: date | None = None) -> str | None:
    """'3 päivää sitten' / 'tänään' / '2 viikkoa sitten' -> ISO date (approximate for months)."""
    if not text:
        return None
    today = today or date.today()
    s = clean_ws(text).lower()
    if "sitten" not in s and s not in _FI_REL_DAYS:
        return None
    if re.search(r"\b(?:minuutti|minuuttia|tunti|tuntia)\b", s) or s in ("tänään", "juuri nyt"):
        return today.isoformat()
    if s == "eilen":
        return (today - timedelta(days=1)).isoformat()
    for pattern, mult in _REL_UNITS:
        m = re.search(pattern, s)
        if m:
            return (today - timedelta(days=int(m.group(1)) * mult)).isoformat()
    return None


def _is_relative_date(text: str) -> bool:
    return bool(re.search(r"sitten\s*$", text, re.I)) or text.lower() in _FI_REL_DAYS


def parse_academicwork_page(html: str, today: date | None = None) -> list[JobListing]:
    """Listing cards of /avoimet-tyopaikat.

    The page is Next.js (RSC flight data, no ``__NEXT_DATA__``) and carries no
    absolute dates, only "N päivää sitten", so ``posted_date`` is derived from that
    and ``deadline`` is not available.
    """
    soup = BeautifulSoup(html, "lxml")
    seen: set[str] = set()
    jobs: list[JobListing] = []
    for a in soup.select("a[href^='/avoimet-tyopaikat/j/']"):
        href = a.get("href", "")
        full_url = urljoin("https://www.academicwork.fi", href)
        if full_url in seen:
            continue
        card = a
        texts: list[str] = []
        for _ in range(8):
            card = card.parent
            if card is None:
                break
            texts = [clean_ws(t) for t in card.stripped_strings if clean_ws(t)]
            if len(texts) >= 3:
                break
        if len(texts) < 3:
            continue
        rel = next((t for t in texts if _is_relative_date(t)), None)
        fields = [t for t in texts if t != rel]
        title = fields[0]
        if len(title) < 4:
            continue
        seen.add(full_url)
        # Card layout: title, [client], location, employment type, contract kind.
        tail = fields[-2:] if len(fields) >= 4 else []
        mid = fields[1:-2] if len(fields) >= 4 else fields[1:]
        company = mid[0] if len(mid) >= 2 else "Academic Work"
        location = mid[-1] if mid else "Finland"
        jobs.append(
            JobListing(
                title=title,
                company=company,
                url=full_url,
                location=location,
                posted_date=parse_relative_fi(rel, today),
                deadline=None,
                employment_type=", ".join(tail) or None,
                portal="academicwork",
                description_snippet=None,
            )
        )
    return jobs


def fetch_academicwork() -> list[JobListing]:
    with make_client(respect_robots=True) as client:
        resp = client.get("https://www.academicwork.fi/avoimet-tyopaikat")
        resp.raise_for_status()
        return parse_academicwork_page(resp.text)


# --------------------------------------------------------------------------- atalent
def parse_atalent_sitemap(xml: str) -> list[str]:
    """Finnish open-position URLs from the sitemap, in order, de-duplicated."""
    soup = BeautifulSoup(xml, "xml")
    urls: list[str] = []
    for loc in soup.find_all("loc"):
        url = clean_ws(loc.get_text())
        if re.match(r"^https://atalent\.fi/fi/open-position/[^/?#]+$", url) and url not in urls:
            urls.append(url)
    return urls


def parse_atalent_job(html: str, url: str) -> JobListing | None:
    posting = _jsonld_jobposting(html)
    if not posting:
        return None
    title = clean_ws(posting.get("title"))
    if not title:
        return None
    return JobListing(
        title=title,
        company=_jsonld_company(posting),
        url=url,
        location=_jsonld_locations(posting),
        posted_date=to_iso_date(posting.get("datePosted")),
        deadline=to_iso_date(posting.get("validThrough")),
        employment_type=_employment(posting.get("employmentType")),
        portal="atalent",
        description_snippet=_plain_text(posting.get("description")),
    )


def fetch_atalent() -> list[JobListing]:
    jobs: list[JobListing] = []
    with make_client(respect_robots=True) as client:
        resp = client.get(ATALENT_SITEMAP)
        resp.raise_for_status()
        urls = parse_atalent_sitemap(resp.text)[:ATALENT_MAX_PAGES]
        for url in urls:
            _pause()
            try:
                page = client.get(url)
                page.raise_for_status()
            except Exception:  # noqa: BLE001 - skip an unavailable posting, keep the rest
                continue
            job = parse_atalent_job(page.text, url)
            if job:
                jobs.append(job)
    return jobs


def all_board_tasks() -> list[tuple[str, Callable[[], list[JobListing]]]]:
    return [
        ("board:duunitori", fetch_duunitori),
        ("board:jobly", fetch_jobly),
        ("board:thehub", fetch_thehub),
        ("board:academicwork", fetch_academicwork),
        ("board:atalent", fetch_atalent),
    ]

"""Direct public ATS scrapers.

Each source is split into a pure ``parse_*`` function (takes already-decoded
JSON/RSS/HTML and returns ``JobListing`` objects, no I/O) and a thin
``fetch_*`` function that performs the HTTP calls via :func:`make_client` and
delegates to the parser.

Sources: Ashby, Greenhouse, Teamtailor RSS, Workday JSON, Lever JSON,
SmartRecruiters JSON, SAP SuccessFactors career-site HTML search pages.
"""

from __future__ import annotations

import html
import re
import xml.etree.ElementTree as ET
from typing import Any, Callable
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from .models import JobListing, clean_ws, looks_finland_or_remote, make_client, to_iso_date

ASHBY_BOARDS: list[tuple[str, str]] = [
    ("ICEYE", "iceye"),
    ("Reaktor", "reaktor"),
    ("Supercell", "supercell"),
    ("Hoxhunt", "hoxhunt"),
]

GREENHOUSE_BOARDS: list[tuple[str, str]] = [
    ("Wolt", "wolt"),
    ("Oura", "oura"),
    ("Smartly", "smartlyio"),
    ("Solita", "solita"),
    ("RELEX Solutions", "relex"),
    ("Housemarque", "housemarque"),
]

TEAMTAILOR_RSS: list[tuple[str, str]] = [
    ("Mandatum", "https://careers.mandatum.fi/jobs.rss"),
    ("Futurice", "https://careers.futurice.com/jobs.rss"),
    ("Columbia Road", "https://columbiaroad.teamtailor.com/jobs.rss"),
    ("Eficode", "https://eficode.teamtailor.com/jobs.rss"),
    ("Granlund", "https://granlund.teamtailor.com/jobs.rss"),
    ("IQM", "https://iqm.teamtailor.com/jobs.rss"),
    ("Sitowise", "https://sitowise.teamtailor.com/jobs.rss"),
    ("Siili Solutions", "https://siili.teamtailor.com/jobs.rss"),
    ("Fingrid", "https://fingrid.teamtailor.com/jobs.rss"),
    ("Huawei", "https://huawei.teamtailor.com/jobs.rss"),
]

WORKDAY_BOARDS: list[tuple[str, str, str, str]] = [
    # (company, host, tenant, site)
    ("UPM", "upm.wd103.myworkdayjobs.com", "upm", "seasonal_careers"),
    ("UPM", "upm.wd103.myworkdayjobs.com", "upm", "careers"),
    ("KONE", "kone.wd3.myworkdayjobs.com", "kone", "Careers"),
]

LEVER_BOARDS: list[tuple[str, str]] = [
    ("Netlight", "netlight"),
]

SMARTRECRUITERS_BOARDS: list[tuple[str, str]] = [
    ("AFRY", "afry"),
    ("Konecranes", "konecranes"),
]

SMARTRECRUITERS_PAGE_SIZE = 100
SMARTRECRUITERS_MAX_PAGES = 5

SUCCESSFACTORS_BOARDS: list[tuple[str, str, str]] = [
    # (company, slug, base_url)
    ("Neste", "neste", "https://jobs.neste.com"),
    ("Kemira", "kemira", "https://careers.kemira.com"),
    ("Wärtsilä", "wartsila", "https://careers.wartsila.com"),
    ("Fortum", "fortum", "https://jobs.fortum.com"),
    ("Outokumpu", "outokumpu", "https://careers.outokumpu.com"),
    ("Nordea", "nordea", "https://careers.nordea.com"),
    ("Hiab", "hiab", "https://careers.hiab.com"),
    ("Vaisala", "vaisala", "https://careers.vaisala.com"),
]

SUCCESSFACTORS_MAX_PAGES = 8

_PAGINATION_RE = re.compile(r"Results\s+(\d+)\s*[–\-]\s*(\d+)\s+of\s+(\d+)", re.IGNORECASE)


def _strip_html(raw: str | None) -> str | None:
    if not raw:
        return None
    if re.search(r"&(lt|gt|amp|quot|#\d+);", raw):  # Greenhouse etc. ship entity-escaped HTML
        raw = html.unescape(raw)
    text = BeautifulSoup(raw, "lxml").get_text(" ", strip=True)
    return clean_ws(text)[:600] or None


def _absolute(url: str | None) -> str | None:
    """Return the URL stripped; ``None`` when empty. Non-https URLs are dropped."""
    if not url:
        return None
    url = url.strip()
    return url if url.startswith("https://") else None


# ---------------------------------------------------------------------------
# Ashby
# ---------------------------------------------------------------------------


def parse_ashby(data: dict[str, Any], company: str, slug: str) -> list[JobListing]:
    jobs: list[JobListing] = []
    for item in data.get("jobs", []):
        loc = item.get("location") or ""
        if not looks_finland_or_remote(loc):
            continue
        job_url = _absolute(item.get("jobUrl") or item.get("applyUrl"))
        if not job_url:
            continue
        emp = (item.get("employmentType") or "").lower() or None
        jobs.append(
            JobListing(
                title=item.get("title", ""),
                company=company,
                url=job_url,
                location=loc or None,
                posted_date=to_iso_date(item.get("publishedAt")),
                deadline=None,
                employment_type=emp,
                portal=f"ashby-{slug}",
                description_snippet=_strip_html(item.get("descriptionHtml") or item.get("descriptionPlain")),
            )
        )
    return jobs


def fetch_ashby(company: str, slug: str) -> list[JobListing]:
    url = f"https://api.ashbyhq.com/posting-api/job-board/{slug}"
    with make_client() as client:
        resp = client.get(url)
        resp.raise_for_status()
        data = resp.json()
    return parse_ashby(data, company, slug)


# ---------------------------------------------------------------------------
# Greenhouse
# ---------------------------------------------------------------------------


def parse_greenhouse(data: dict[str, Any], company: str, slug: str) -> list[JobListing]:
    jobs: list[JobListing] = []
    for item in data.get("jobs", []):
        loc = (item.get("location") or {}).get("name") or ""
        if not looks_finland_or_remote(loc):
            continue
        job_url = _absolute(item.get("absolute_url"))
        if not job_url:
            continue
        jobs.append(
            JobListing(
                title=item.get("title", ""),
                company=company,
                url=job_url,
                location=loc or None,
                posted_date=to_iso_date(item.get("first_published") or item.get("updated_at")),
                deadline=None,
                employment_type=None,
                portal=f"greenhouse-{slug}",
                description_snippet=_strip_html(item.get("content")),
            )
        )
    return jobs


def fetch_greenhouse(company: str, slug: str) -> list[JobListing]:
    url = f"https://boards-api.greenhouse.io/v1/boards/{slug}/jobs?content=true"
    with make_client() as client:
        resp = client.get(url)
        resp.raise_for_status()
        data = resp.json()
    return parse_greenhouse(data, company, slug)


# ---------------------------------------------------------------------------
# Teamtailor (RSS)
# ---------------------------------------------------------------------------


def teamtailor_slug(company: str) -> str:
    return company.lower().replace(" ", "-")


def parse_teamtailor_rss(xml_text: str, company: str) -> list[JobListing]:
    root = ET.fromstring(xml_text)
    ns = {"tt": "https://teamtailor.com/locations"}
    portal = f"teamtailor-{teamtailor_slug(company)}"
    jobs: list[JobListing] = []
    for item in root.findall("./channel/item"):
        title = (item.findtext("title") or "").strip()
        link = _absolute(item.findtext("link"))
        if not title or not link:
            continue
        locs = []
        for loc_el in item.findall(".//tt:location", ns):
            city = (loc_el.findtext("tt:city", default="", namespaces=ns) or "").strip()
            country = (loc_el.findtext("tt:country", default="", namespaces=ns) or "").strip()
            piece = ", ".join(p for p in (city, country) if p)
            if piece:
                locs.append(piece)
        loc_str = " / ".join(dict.fromkeys(locs)) if locs else None
        if loc_str and not looks_finland_or_remote(loc_str):
            continue
        jobs.append(
            JobListing(
                title=title,
                company=company,
                url=link,
                location=loc_str,
                posted_date=to_iso_date(item.findtext("pubDate")),
                deadline=None,
                employment_type=None,
                portal=portal,
                description_snippet=_strip_html(item.findtext("description")),
            )
        )
    return jobs


def fetch_teamtailor_rss(company: str, rss_url: str) -> list[JobListing]:
    with make_client() as client:
        resp = client.get(rss_url)
        resp.raise_for_status()
    return parse_teamtailor_rss(resp.text, company)


# ---------------------------------------------------------------------------
# Workday (JSON search API, POST)
# ---------------------------------------------------------------------------


def parse_workday(
    data: dict[str, Any], company: str, host: str, tenant: str, site: str
) -> list[JobListing]:
    base_url = f"https://{host}/en-US/{site}"
    jobs: list[JobListing] = []
    for item in data.get("jobPostings", []):
        title = (item.get("title") or "").strip()
        ext_path = item.get("externalPath") or ""
        loc = item.get("locationsText") or ""
        if not title or not ext_path:
            continue
        if loc and not looks_finland_or_remote(loc):
            continue
        jobs.append(
            JobListing(
                title=title,
                company=company,
                url=f"{base_url}{ext_path}",
                location=loc or None,
                posted_date=to_iso_date(item.get("postedOn")),
                deadline=None,
                employment_type=None,
                portal=f"workday-{tenant}-{site}",
                description_snippet=clean_ws(" | ".join(item.get("bulletFields") or [])) or None,
            )
        )
    return jobs


def fetch_workday(company: str, host: str, tenant: str, site: str, limit: int = 20, max_pages: int = 3) -> list[JobListing]:
    api_url = f"https://{host}/wday/cxs/{tenant}/{site}/jobs"
    jobs: list[JobListing] = []
    with make_client() as client:
        for page in range(max_pages):
            payload = {"limit": limit, "offset": page * limit, "searchText": "Finland"}
            if site == "seasonal_careers":
                payload["searchText"] = ""
            resp = client.post(
                api_url,
                json=payload,
                headers={"Accept": "application/json", "Content-Type": "application/json"},
            )
            resp.raise_for_status()
            data = resp.json()
            postings = data.get("jobPostings", [])
            if not postings:
                break
            jobs.extend(parse_workday(data, company, host, tenant, site))
            if len(postings) < limit:
                break
    return jobs


# ---------------------------------------------------------------------------
# Lever (public postings JSON)
# ---------------------------------------------------------------------------


def parse_lever(data: list[dict[str, Any]], company: str, slug: str) -> list[JobListing]:
    jobs: list[JobListing] = []
    for item in data:
        cats = item.get("categories") or {}
        loc = cats.get("location") or ""
        all_locs = [x for x in (cats.get("allLocations") or []) if x]
        if not (looks_finland_or_remote(loc) or any(looks_finland_or_remote(x) for x in all_locs)):
            continue
        job_url = _absolute(item.get("hostedUrl"))
        if not job_url:
            continue
        location = loc or " / ".join(all_locs) or None
        emp = (cats.get("commitment") or "").strip().lower().replace(" ", "_") or None
        jobs.append(
            JobListing(
                title=item.get("text") or "",
                company=company,
                url=job_url,
                location=location,
                posted_date=to_iso_date(item.get("createdAt")),
                deadline=None,
                employment_type=emp,
                portal=f"lever-{slug}",
                description_snippet=_strip_html(item.get("descriptionPlain") or item.get("description")),
            )
        )
    return jobs


def fetch_lever(company: str, slug: str) -> list[JobListing]:
    url = f"https://api.lever.co/v0/postings/{slug}?mode=json"
    with make_client() as client:
        resp = client.get(url)
        resp.raise_for_status()
        data = resp.json()
    return parse_lever(data, company, slug)


# ---------------------------------------------------------------------------
# SmartRecruiters (public postings JSON, paginated)
# ---------------------------------------------------------------------------


def parse_smartrecruiters(data: dict[str, Any], company: str, slug: str) -> list[JobListing]:
    jobs: list[JobListing] = []
    for item in data.get("content", []):
        title = (item.get("name") or "").strip()
        job_id = item.get("id")
        if not title or not job_id:
            continue
        loc = item.get("location") or {}
        loc_str = loc.get("fullLocation") or ", ".join(
            p for p in (loc.get("city"), loc.get("region"), loc.get("country")) if p
        )
        if not looks_finland_or_remote(loc_str):
            continue
        ident = (item.get("company") or {}).get("identifier") or slug
        job_url = f"https://jobs.smartrecruiters.com/{ident}/{job_id}"
        emp = ((item.get("typeOfEmployment") or {}).get("label") or "").strip().lower().replace(" ", "_") or None
        jobs.append(
            JobListing(
                title=title,
                company=company,
                url=job_url,
                location=loc_str or None,
                posted_date=to_iso_date(item.get("releasedDate")),
                deadline=None,
                employment_type=emp,
                portal=f"smartrecruiters-{slug}",
                description_snippet=None,
            )
        )
    return jobs


def fetch_smartrecruiters(company: str, slug: str) -> list[JobListing]:
    base = f"https://api.smartrecruiters.com/v1/companies/{slug}/postings"
    jobs: list[JobListing] = []
    with make_client() as client:
        offset = 0
        for _ in range(SMARTRECRUITERS_MAX_PAGES):
            resp = client.get(
                base,
                params={"country": "fi", "limit": SMARTRECRUITERS_PAGE_SIZE, "offset": offset},
            )
            resp.raise_for_status()
            data = resp.json()
            content = data.get("content", [])
            jobs.extend(parse_smartrecruiters(data, company, slug))
            offset += SMARTRECRUITERS_PAGE_SIZE
            if not content or offset >= int(data.get("totalFound") or 0):
                break
    return jobs


# ---------------------------------------------------------------------------
# SAP SuccessFactors career-site HTML search (never /services/ RSS: robots disallows it)
# ---------------------------------------------------------------------------


def parse_pagination_label(text: str | None) -> tuple[int, int, int] | None:
    """Parse ``"Results 1 – 25 of 52"`` into ``(first, last, total)``; ``None`` if absent."""
    if not text:
        return None
    m = _PAGINATION_RE.search(clean_ws(text))
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def parse_successfactors(html: str, company: str, slug: str, base_url: str) -> list[JobListing]:
    soup = BeautifulSoup(html, "lxml")
    portal = f"successfactors-{slug}"
    jobs: list[JobListing] = []
    for row in soup.select("tr.data-row"):
        link = row.select_one("a.jobTitle-link")
        title = clean_ws(link.get_text(" ")) if link else ""
        href = (link.get("href") or "").strip() if link else ""
        if not title or not href:
            continue
        job_url = urljoin(base_url, href)
        if not job_url.startswith("https://"):
            continue
        loc_el = row.select_one("span.jobLocation")
        loc = clean_ws(loc_el.get_text(" ")) if loc_el else ""
        # The search is already server-side filtered to Finland; a "+N more…" suffix means
        # Finland is one of the hidden extra locations, so only filter single-location rows.
        multi_location = bool(re.search(r"\+\d+\s+more", loc))
        if loc and not multi_location and not looks_finland_or_remote(loc):
            continue
        date_el = row.select_one("span.jobDate")
        dept_el = row.select_one("span.jobDepartment")
        dept = clean_ws(dept_el.get_text(" ")) if dept_el else ""
        jobs.append(
            JobListing(
                title=title,
                company=company,
                url=job_url,
                location=loc or None,
                posted_date=to_iso_date(date_el.get_text(" ") if date_el else None),
                deadline=None,
                employment_type=None,
                portal=portal,
                description_snippet=dept or None,
            )
        )
    return jobs


def fetch_successfactors(company: str, slug: str, base_url: str) -> list[JobListing]:
    jobs: list[JobListing] = []
    seen: set[str] = set()
    with make_client(respect_robots=True) as client:
        startrow = 0
        total: int | None = None
        for _ in range(SUCCESSFACTORS_MAX_PAGES):
            resp = client.get(
                f"{base_url}/search/",
                params={"q": "", "locationsearch": "Finland", "startrow": startrow},
            )
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "lxml")
            rows = len(soup.select("tr.data-row"))
            for job in parse_successfactors(resp.text, company, slug, base_url):
                if job.url not in seen:
                    seen.add(job.url)
                    jobs.append(job)
            label_el = soup.select_one(".paginationLabel")
            label = parse_pagination_label(label_el.get_text(" ") if label_el else None)
            if label:
                total = label[2]
            if rows == 0:
                break
            startrow += rows
            if total is None or startrow >= total:
                break
    return jobs


# ---------------------------------------------------------------------------
# Task registry
# ---------------------------------------------------------------------------


def all_ats_tasks() -> list[tuple[str, Callable[[], list[JobListing]]]]:
    tasks: list[tuple[str, Callable[[], list[JobListing]]]] = []
    for company, slug in ASHBY_BOARDS:
        tasks.append((f"ashby:{slug}", lambda c=company, s=slug: fetch_ashby(c, s)))
    for company, slug in GREENHOUSE_BOARDS:
        tasks.append((f"greenhouse:{slug}", lambda c=company, s=slug: fetch_greenhouse(c, s)))
    for company, rss_url in TEAMTAILOR_RSS:
        tasks.append((f"teamtailor:{teamtailor_slug(company)}", lambda c=company, u=rss_url: fetch_teamtailor_rss(c, u)))
    for company, host, tenant, site in WORKDAY_BOARDS:
        tasks.append((f"workday:{tenant}:{site}", lambda c=company, h=host, t=tenant, s=site: fetch_workday(c, h, t, s)))
    for company, slug in LEVER_BOARDS:
        tasks.append((f"lever:{slug}", lambda c=company, s=slug: fetch_lever(c, s)))
    for company, slug in SMARTRECRUITERS_BOARDS:
        tasks.append((f"smartrecruiters:{slug}", lambda c=company, s=slug: fetch_smartrecruiters(c, s)))
    for company, slug, base_url in SUCCESSFACTORS_BOARDS:
        tasks.append((f"successfactors:{slug}", lambda c=company, s=slug, b=base_url: fetch_successfactors(c, s, b)))
    return tasks

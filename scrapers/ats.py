"""Direct public ATS scrapers (Ashby, Greenhouse, Teamtailor RSS, Workday JSON)."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from datetime import datetime
from typing import Callable

from bs4 import BeautifulSoup

from .models import JobListing, clean_ws, looks_finland_or_remote, make_client

ASHBY_BOARDS: list[tuple[str, str]] = [
    ("ICEYE", "iceye"),
]

GREENHOUSE_BOARDS: list[tuple[str, str]] = [
    ("Wolt", "wolt"),
    ("Oura", "oura"),
    ("Smartly", "smartlyio"),
]

TEAMTAILOR_RSS: list[tuple[str, str]] = [
    ("Mandatum", "https://careers.mandatum.fi/jobs.rss"),
    ("Futurice", "https://careers.futurice.com/jobs.rss"),
    ("Swappie", "https://careers.swappie.com/jobs.rss"),
    ("Columbia Road", "https://columbiaroad.teamtailor.com/jobs.rss"),
]

WORKDAY_BOARDS: list[tuple[str, str, str, str]] = [
    # (company, host, tenant, site)
    ("UPM", "upm.wd103.myworkdayjobs.com", "upm", "seasonal_careers"),
    ("UPM", "upm.wd103.myworkdayjobs.com", "upm", "careers"),
    ("KONE", "kone.wd3.myworkdayjobs.com", "kone", "Careers"),
]


def _iso_from_str(value: str | None) -> str | None:
    if not value:
        return None
    m = re.search(r"(\d{4}-\d{2}-\d{2})", value)
    if m:
        return m.group(1)
    for fmt in ("%a, %d %b %Y %H:%M:%S %z", "%a, %d %b %Y %H:%M:%S %Z"):
        try:
            return datetime.strptime(value.strip(), fmt).date().isoformat()
        except ValueError:
            pass
    return None


def _strip_html(raw: str | None) -> str | None:
    if not raw:
        return None
    text = BeautifulSoup(raw, "lxml").get_text(" ", strip=True)
    return clean_ws(text)[:600] or None


def fetch_ashby(company: str, slug: str) -> list[JobListing]:
    url = f"https://api.ashbyhq.com/posting-api/job-board/{slug}"
    with make_client() as client:
        resp = client.get(url)
        resp.raise_for_status()
        data = resp.json()

    jobs: list[JobListing] = []
    for item in data.get("jobs", []):
        loc = item.get("location") or ""
        if not looks_finland_or_remote(loc):
            continue
        job_url = item.get("jobUrl") or item.get("applyUrl")
        if not job_url:
            continue
        emp = (item.get("employmentType") or "").lower() or None
        jobs.append(
            JobListing(
                title=item.get("title", ""),
                company=company,
                url=job_url,
                location=loc or None,
                posted_date=_iso_from_str(item.get("publishedAt")),
                deadline=None,
                employment_type=emp,
                portal=f"ashby-{slug}",
                description_snippet=_strip_html(item.get("descriptionHtml") or item.get("descriptionPlain")),
            )
        )
    return jobs


def fetch_greenhouse(company: str, slug: str) -> list[JobListing]:
    url = f"https://boards-api.greenhouse.io/v1/boards/{slug}/jobs?content=true"
    with make_client() as client:
        resp = client.get(url)
        resp.raise_for_status()
        data = resp.json()

    jobs: list[JobListing] = []
    for item in data.get("jobs", []):
        loc = (item.get("location") or {}).get("name") or ""
        if not looks_finland_or_remote(loc):
            continue
        job_url = item.get("absolute_url")
        if not job_url:
            continue
        jobs.append(
            JobListing(
                title=item.get("title", ""),
                company=company,
                url=job_url,
                location=loc or None,
                posted_date=_iso_from_str(item.get("first_published") or item.get("updated_at")),
                deadline=None,
                employment_type=None,
                portal=f"greenhouse-{slug}",
                description_snippet=_strip_html(item.get("content")),
            )
        )
    return jobs


def fetch_teamtailor_rss(company: str, rss_url: str) -> list[JobListing]:
    with make_client() as client:
        resp = client.get(rss_url)
        resp.raise_for_status()
        root = ET.fromstring(resp.text)

    ns = {"tt": "https://teamtailor.com/locations"}
    jobs: list[JobListing] = []
    for item in root.findall("./channel/item"):
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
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
                posted_date=_iso_from_str(item.findtext("pubDate")),
                deadline=None,
                employment_type=None,
                portal=f"teamtailor-{company.lower().replace(' ', '-')}",
                description_snippet=_strip_html(item.findtext("description")),
            )
        )
    return jobs


def fetch_workday(company: str, host: str, tenant: str, site: str, limit: int = 20, max_pages: int = 3) -> list[JobListing]:
    api_url = f"https://{host}/wday/cxs/{tenant}/{site}/jobs"
    base_url = f"https://{host}/en-US/{site}"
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
            for item in postings:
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
                        posted_date=_iso_from_str(item.get("postedOn")),
                        deadline=None,
                        employment_type=None,
                        portal=f"workday-{tenant}-{site}",
                        description_snippet=clean_ws(" | ".join(item.get("bulletFields") or [])) or None,
                    )
                )
            if len(postings) < limit:
                break
    return jobs


def all_ats_tasks() -> list[tuple[str, Callable[[], list[JobListing]]]]:
    tasks: list[tuple[str, Callable[[], list[JobListing]]]] = []
    for company, slug in ASHBY_BOARDS:
        tasks.append((f"ashby:{slug}", lambda c=company, s=slug: fetch_ashby(c, s)))
    for company, slug in GREENHOUSE_BOARDS:
        tasks.append((f"greenhouse:{slug}", lambda c=company, s=slug: fetch_greenhouse(c, s)))
    for company, rss_url in TEAMTAILOR_RSS:
        tasks.append((f"teamtailor:{company.lower()}", lambda c=company, u=rss_url: fetch_teamtailor_rss(c, u)))
    for company, host, tenant, site in WORKDAY_BOARDS:
        tasks.append((f"workday:{tenant}:{site}", lambda c=company, h=host, t=tenant, s=site: fetch_workday(c, h, t, s)))
    return tasks

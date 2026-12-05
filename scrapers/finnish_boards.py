"""Deterministic Finnish & Nordic public job board scrapers."""

from __future__ import annotations

import re
from typing import Callable
from urllib.parse import quote_plus, urljoin

from bs4 import BeautifulSoup

from .models import JobListing, clean_ws, make_client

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

THEHUB_QUERIES = [
    "intern",
    "trainee",
    "associate",
    "analyst",
    "growth",
]


def fetch_duunitori() -> list[JobListing]:
    seen_urls: set[str] = set()
    jobs: list[JobListing] = []
    with make_client() as client:
        for query, area in DUUNITORI_QUERIES:
            url = f"https://duunitori.fi/tyopaikat?haku={quote_plus(query)}&alue={quote_plus(area)}"
            resp = client.get(url)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "lxml")
            for card in soup.select(".job-box"):
                link_el = card.select_one("a.job-box__hover[href]")
                if not link_el:
                    continue
                href = link_el.get("href", "")
                if not href.startswith("/tyopaikat/tyo/") or href.endswith("/lisaa_suosikkeihin"):
                    continue
                full_url = urljoin("https://duunitori.fi", href)
                if full_url in seen_urls:
                    continue
                seen_urls.add(full_url)
                title_el = card.select_one("h3.job-box__title")
                title = clean_ws(title_el.get_text(" ")) if title_el else clean_ws(link_el.get_text(" "))
                company = link_el.get("data-company") or None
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
                posted = clean_ws(date_el.get_text(" ")) if date_el else None
                if not title:
                    continue
                jobs.append(
                    JobListing(
                        title=title,
                        company=company,
                        url=full_url,
                        location=location,
                        posted_date=None,
                        deadline=None,
                        employment_type=None,
                        portal="duunitori",
                        description_snippet=posted,
                    )
                )
    return jobs


def fetch_jobly() -> list[JobListing]:
    seen_urls: set[str] = set()
    jobs: list[JobListing] = []
    with make_client() as client:
        for query in JOBLY_QUERIES:
            url = f"https://www.jobly.fi/tyopaikat?search={quote_plus(query)}"
            resp = client.get(url)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "lxml")
            for article in soup.select("article.node-job"):
                link_el = article.select_one("h2 a[href], a.recruiter-job-link[href], a[href*='/tyopaikka/']")
                if not link_el:
                    continue
                full_url = urljoin("https://www.jobly.fi", link_el["href"])
                if full_url in seen_urls:
                    continue
                seen_urls.add(full_url)
                h2 = article.select_one("h2")
                title = clean_ws(h2.get_text(" ")) if h2 else clean_ws(link_el.get("title") or link_el.get_text(" "))
                comp_el = article.select_one(
                    ".recruiter-company-profile-job-organization, .field--name-field-company, .job__company"
                )
                company = clean_ws(comp_el.get_text(" ")) if comp_el else None
                loc_el = article.select_one(".location, .field--name-field-location, .job__location")
                location = clean_ws(loc_el.get_text(" ")) if loc_el else None
                if not company or not location:
                    text_lines = [clean_ws(t) for t in article.stripped_strings if clean_ws(t)]
                    if not company and len(text_lines) >= 2:
                        cand = next((t for t in text_lines if t != title and not t.startswith("Julkaistu")), None)
                        company = cand
                if not title:
                    continue
                jobs.append(
                    JobListing(
                        title=title,
                        company=company,
                        url=full_url,
                        location=location or "Finland",
                        posted_date=None,
                        deadline=None,
                        employment_type=None,
                        portal="jobly",
                    )
                )
    return jobs


def fetch_thehub() -> list[JobListing]:
    seen_urls: set[str] = set()
    jobs: list[JobListing] = []
    with make_client() as client:
        for query in THEHUB_QUERIES:
            url = f"https://thehub.io/jobs?countryCode=FI&search={quote_plus(query)}"
            resp = client.get(url)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "lxml")
            for a in soup.select("a[href^='/jobs/']"):
                href = a.get("href", "")
                if not re.match(r"^/jobs/[a-f0-9]{16,}$", href):
                    continue
                full_url = urljoin("https://thehub.io", href)
                if full_url in seen_urls:
                    continue
                card = a.find_parent(["div", "article", "li"]) or a
                texts = [clean_ws(t) for t in card.stripped_strings if clean_ws(t)]
                if not texts:
                    card = card.parent or card
                    texts = [clean_ws(t) for t in card.stripped_strings if clean_ws(t)]
                if not texts:
                    continue
                seen_urls.add(full_url)
                title = texts[0]
                company = texts[1] if len(texts) > 1 else None
                location = next((t for t in texts[2:] if "," in t or "Finland" in t or "Helsinki" in t or "Remote" in t), "Finland")
                jobs.append(
                    JobListing(
                        title=title,
                        company=company,
                        url=full_url,
                        location=location,
                        posted_date=None,
                        deadline=None,
                        employment_type=None,
                        portal="thehub",
                        description_snippet=" | ".join(texts[:6])[:300],
                    )
                )
    return jobs


def fetch_academicwork() -> list[JobListing]:
    seen_urls: set[str] = set()
    jobs: list[JobListing] = []
    with make_client() as client:
        url = "https://www.academicwork.fi/avoimet-tyopaikat"
        resp = client.get(url)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "lxml")
        for a in soup.select("a[href^='/avoimet-tyopaikat/j/']"):
            href = a.get("href", "")
            full_url = urljoin("https://www.academicwork.fi", href)
            if full_url in seen_urls:
                continue
            card = a.find_parent(["article", "li", "div"]) or a
            texts = [clean_ws(t) for t in card.stripped_strings if clean_ws(t)]
            if not texts and card.parent:
                texts = [clean_ws(t) for t in card.parent.stripped_strings if clean_ws(t)]
            title = texts[0] if texts else clean_ws(href.split("/j/")[1].split("/")[0].replace("-", " ")).title()
            if not title or len(title) < 4:
                continue
            seen_urls.add(full_url)
            location = next((t for t in texts[1:] if any(c in t for c in ("Helsinki", "Espoo", "Tampere", "Vantaa", "Turku", "Oulu", "Etä", "Hybrid"))), "Finland")
            jobs.append(
                JobListing(
                    title=title,
                    company="Academic Work",
                    url=full_url,
                    location=location,
                    posted_date=None,
                    deadline=None,
                    employment_type=None,
                    portal="academicwork",
                    description_snippet=" | ".join(texts[:6])[:300],
                )
            )
    return jobs


def all_board_tasks() -> list[tuple[str, Callable[[], list[JobListing]]]]:
    return [
        ("board:duunitori", fetch_duunitori),
        ("board:jobly", fetch_jobly),
        ("board:thehub", fetch_thehub),
        ("board:academicwork", fetch_academicwork),
    ]

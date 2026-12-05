"""Canonical job listing schema and polite HTTP client for nordic-job-feed."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from datetime import date
from typing import Any

import httpx

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

FINLAND_LOCATION_RE = re.compile(
    r"\b(finland|suomi|helsinki|espoo|tampere|vantaa|turku|oulu|jyväskylä|"
    r"kuopio|lahti|vaasa|pirkanmaa|uusimaa|remote|hybrid|nordic|emea|europe)\b",
    re.IGNORECASE,
)


@dataclass
class JobListing:
    title: str
    company: str | None
    url: str
    location: str | None
    posted_date: str | None
    deadline: str | None
    employment_type: str | None
    portal: str
    source: str = "cli"
    description_snippet: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["title"] = clean_ws(self.title)
        d["company"] = clean_ws(self.company) if self.company else None
        d["url"] = self.url.strip()
        d["location"] = clean_ws(self.location) if self.location else None
        d["description_snippet"] = (
            clean_ws(self.description_snippet)[:600] if self.description_snippet else None
        )
        return d


def clean_ws(text: str | None) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip()


def today_iso() -> str:
    return date.today().isoformat()


def make_client(timeout: float = 15.0) -> httpx.Client:
    return httpx.Client(
        timeout=timeout,
        follow_redirects=True,
        headers={
            "User-Agent": USER_AGENT,
            "Accept-Language": "fi-FI,fi;q=0.9,en-US;q=0.8,en;q=0.7",
        },
    )


def looks_finland_or_remote(location: str | None) -> bool:
    if not location:
        return True
    return bool(FINLAND_LOCATION_RE.search(location))

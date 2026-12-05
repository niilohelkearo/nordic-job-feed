"""Offline tests for the shared scraper layer and the CONTRACT.md §1 feed schema.

Parser-specific tests live in test_scrapers_ats.py and test_scrapers_boards.py and
are re-exported at the bottom of this module so ``pytest tests/test_scrapers.py``
runs the full scraper suite.
"""

from __future__ import annotations

import httpx
import pytest

import scrape_feed
from scrapers import models
from scrapers.models import JobListing, PoliteClient, RobotsDisallowed, RobotsRules, to_iso_date


@pytest.fixture(autouse=True)
def _reset_robots_cache():
    models._robots_cache.clear()
    yield
    models._robots_cache.clear()


def _job(**overrides) -> JobListing:
    base = dict(
        title="  Summer   Trainee ",
        company="Example Oy",
        url="https://example.com/job/1 ",
        location="Helsinki",
        posted_date="2026-12-01",
        deadline=None,
        employment_type=None,
        portal="test",
    )
    base.update(overrides)
    return JobListing(**base)


# --- schema ------------------------------------------------------------------


def test_to_dict_has_exact_contract_keys_and_cleans_whitespace():
    d = _job(description_snippet="x" * 700, company="  ").to_dict()
    assert tuple(d) == scrape_feed.RESULT_KEYS
    assert d["title"] == "Summer Trainee"
    assert d["url"] == "https://example.com/job/1"
    assert d["company"] is None  # blank -> null, never ""
    assert len(d["description_snippet"]) == 600
    assert d["source"] == "cli"
    assert scrape_feed.validate_result(d) == []


@pytest.mark.parametrize(
    "override, fragment",
    [
        ({"posted_date": "1.12.2026"}, "posted_date"),
        ({"source": "rss"}, "source"),
        ({"url": "/relative"}, "absolute"),
    ],
)
def test_validate_result_flags_contract_violations(override, fragment):
    d = _job().to_dict()
    d.update(override)
    assert any(fragment in e for e in scrape_feed.validate_result(d))


def test_dedupe_by_url_and_company_title():
    jobs = [
        _job(url="https://a.example/1"),
        _job(url="https://a.example/1/"),  # same url modulo slash/case
        _job(url="https://b.example/2"),  # same company + title
        _job(url="https://c.example/3", title="Other role"),
    ]
    out = scrape_feed._dedupe(jobs)
    assert [d["url"] for d in out] == ["https://a.example/1", "https://c.example/3"]


# --- dates -------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("2026-12-01T10:00:00Z", "2026-12-01"),
        ("04.12.2026,", "2026-12-04"),
        ("1 Dec 2026", "2026-12-01"),
        ("Dec 4, 2026", "2026-12-04"),
        ("Sat, 05 Dec 2026 10:00:00 +0000", "2026-12-05"),
        ("31.02.2026", None),
        ("", None),
        (None, None),
        ("soon", None),
    ],
)
def test_to_iso_date(raw, expected):
    assert to_iso_date(raw) == expected


def test_finland_location_filter():
    assert models.looks_finland_or_remote("Porvoo, FI")
    assert models.looks_finland_or_remote("Remote - EMEA")
    assert models.looks_finland_or_remote(None)
    assert not models.looks_finland_or_remote("Stockholm, Sweden")


# --- robots.txt --------------------------------------------------------------

DUUNITORI_STYLE = """
User-agent: *
Disallow: /

User-agent: Bingbot
Disallow:
"""

WILDCARD = """
User-agent: Googlebot
User-agent: *
Disallow: /tyopaikat/tyo/*/lisaa_suosikkeihin$
Disallow: /services/
Allow: /services/public
"""


def test_robots_disallow_all_for_star_agent():
    rules = RobotsRules.parse(DUUNITORI_STYLE)
    assert not rules.allowed("https://duunitori.fi/tyopaikat?haku=trainee")


def test_robots_wildcards_anchor_and_longest_match():
    rules = RobotsRules.parse(WILDCARD)
    assert not rules.allowed("https://x.fi/tyopaikat/tyo/abc-123/lisaa_suosikkeihin")
    assert rules.allowed("https://x.fi/tyopaikat/tyo/abc-123/lisaa_suosikkeihin/more")
    assert rules.allowed("https://x.fi/tyopaikat/tyo/abc-123")
    assert not rules.allowed("https://x.fi/services/rss/job/")
    assert rules.allowed("https://x.fi/services/public/feed")


def test_robots_empty_disallow_allows_everything():
    assert RobotsRules.parse("User-agent: *\nDisallow:\n").allowed("https://x.fi/anything")


def _mock(handler) -> PoliteClient:
    return PoliteClient(transport=httpx.MockTransport(handler), sleep=lambda s: None, respect_robots=True)


def test_client_raises_robots_disallowed_and_never_fetches_page():
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        if request.url.path == "/robots.txt":
            return httpx.Response(200, text=DUUNITORI_STYLE)
        return httpx.Response(200, text="<html></html>")

    with _mock(handler) as client, pytest.raises(RobotsDisallowed):
        client.get("https://blocked.example/tyopaikat")
    assert seen == ["/robots.txt"]


def test_missing_robots_allows_and_unreachable_robots_disallows():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "nofile.example":
            return httpx.Response(404) if request.url.path == "/robots.txt" else httpx.Response(200, text="ok")
        return httpx.Response(503)

    with _mock(handler) as client:
        assert client.get("https://nofile.example/jobs").text == "ok"
        with pytest.raises(RobotsDisallowed):
            client.get("https://down.example/jobs")


# --- retry / backoff ---------------------------------------------------------


def test_retries_on_429_then_succeeds_with_retry_after():
    calls = {"n": 0}
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(429, headers={"Retry-After": "2"})
        return httpx.Response(200, json={"ok": True})

    client = PoliteClient(transport=httpx.MockTransport(handler), sleep=sleeps.append)
    with client:
        resp = client.post("https://api.example/jobs", json={})
    assert resp.status_code == 200
    assert calls["n"] == 3
    assert sleeps == [2.0, 2.0]


def test_gives_up_after_max_attempts_with_exponential_backoff():
    sleeps: list[float] = []
    client = PoliteClient(transport=httpx.MockTransport(lambda r: httpx.Response(502)), sleep=sleeps.append)
    with client:
        resp = client.get("https://api.example/jobs")
    assert resp.status_code == 502
    assert sleeps == [models.BACKOFF_BASE_S, models.BACKOFF_BASE_S * 2]


def test_does_not_retry_client_errors():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(404)

    with PoliteClient(transport=httpx.MockTransport(handler), sleep=lambda s: None) as client:
        assert client.get("https://api.example/missing").status_code == 404
    assert calls["n"] == 1


def test_retries_transport_errors():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ConnectError("boom", request=request)
        return httpx.Response(200)

    with PoliteClient(transport=httpx.MockTransport(handler), sleep=lambda s: None) as client:
        assert client.get("https://api.example/x").status_code == 200


# --- longitudinal ghost-job history index ------------------------------------


def test_update_history_index_tracks_days_open_and_reposts():
    from datetime import date
    from scrape_feed import update_history_index, validate_result

    base_row = {
        "title": "Strategy Trainee",
        "company": "Example Oy",
        "url": "https://example.fi/jobs/1",
        "location": "Helsinki",
        "posted_date": "2026-12-01",
        "deadline": None,
        "employment_type": "fulltime",
        "portal": "ashby-example",
        "source": "cli",
        "description_snippet": "Strategy role",
    }
    history = {}
    rows1, history = update_history_index([base_row], history, today=date(2026, 12, 1))
    assert rows1[0]["first_seen_in_feed"] == "2026-12-01"
    assert rows1[0]["days_open"] == 1
    assert rows1[0]["repost_count"] == 0
    assert validate_result(rows1[0]) == []

    # Consecutive day -> days_open increments, repost_count stays 0
    rows2, history = update_history_index([base_row], history, today=date(2026, 12, 2))
    assert rows2[0]["days_open"] == 2
    assert rows2[0]["repost_count"] == 0

    # Missing for >= 3 days then reappearing -> repost_count increments
    rows3, history = update_history_index([base_row], history, today=date(2026, 12, 6))
    assert rows3[0]["days_open"] == 6
    assert rows3[0]["repost_count"] == 1
    assert validate_result(rows3[0]) == []


# --- parser suites -------------------------------------------------------------
# ATS and board parser tests live in cases_ats.py / cases_boards.py (named so pytest
# does not collect them twice) and are pulled in here so this file is the single
# entry point required by prompts/01: ``uv run pytest tests/test_scrapers.py``.
from cases_ats import *  # noqa: E402,F401,F403
from cases_boards import *  # noqa: E402,F401,F403

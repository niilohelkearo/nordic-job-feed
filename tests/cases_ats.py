"""Offline tests for scrapers/ats.py parsers (no network)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import httpx
import pytest

from scrapers import ats, models
from scrapers.models import PoliteClient

FIXTURES = Path(__file__).parent / "fixtures" / "ats"

EXPECTED_KEYS = {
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
}
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _load_json(name: str):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def _load_text(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


def _assert_listing_shape(jobs):
    for job in jobs:
        d = job.to_dict()
        assert set(d) == EXPECTED_KEYS
        assert d["source"] == "cli"
        assert d["posted_date"] is None or DATE_RE.match(d["posted_date"]), d["posted_date"]
        assert d["url"].startswith("https://"), d["url"]
        assert d["title"]
        assert d["portal"]


def test_parse_ashby_filters_non_finland_and_keeps_remote():
    jobs = ats.parse_ashby(_load_json("ashby.json"), "ICEYE", "iceye")
    assert len(jobs) == 2
    assert [j.title for j in jobs] == ["Senior Backend Engineer", "Machine Learning Engineer"]
    first = jobs[0]
    assert first.posted_date == "2026-11-20"
    assert first.employment_type == "fulltime"
    assert first.portal == "ashby-iceye"
    assert first.description_snippet == "Build satellite data pipelines in Python and Go."
    assert jobs[1].description_snippet == "Train models on SAR imagery."
    _assert_listing_shape(jobs)


def test_parse_greenhouse_filters_and_parses_dates():
    jobs = ats.parse_greenhouse(_load_json("greenhouse.json"), "Wolt", "wolt")
    assert len(jobs) == 2
    assert jobs[0].title == "Data Analyst"
    assert jobs[0].posted_date == "2026-11-25"
    assert jobs[0].description_snippet == "Analyse & report on delivery metrics."
    assert jobs[1].title == "Game Designer"
    assert jobs[1].posted_date == "2026-10-01"
    assert jobs[1].portal == "greenhouse-wolt"
    _assert_listing_shape(jobs)


def test_parse_teamtailor_rss_filters_and_uses_slug_portal():
    jobs = ats.parse_teamtailor_rss(_load_text("teamtailor.xml"), "Eficode")
    assert len(jobs) == 2
    assert [j.title for j in jobs] == ["Frontend Developer", "Cloud Architect"]
    assert jobs[0].location == "Tampere, Finland"
    assert jobs[1].location == "Helsinki, Finland / Remote, Finland"
    assert jobs[0].posted_date == "2026-12-01"
    assert jobs[0].portal == "teamtailor-eficode"
    assert jobs[0].description_snippet == "Build React apps for our clients."
    _assert_listing_shape(jobs)


def test_teamtailor_slug_for_multi_word_company():
    jobs = ats.parse_teamtailor_rss(_load_text("teamtailor.xml"), "Siili Solutions")
    assert jobs and all(j.portal == "teamtailor-siili-solutions" for j in jobs)


def test_parse_workday_filters_and_handles_relative_dates():
    jobs = ats.parse_workday(_load_json("workday.json"), "UPM", "upm.wd103.myworkdayjobs.com", "upm", "careers")
    assert len(jobs) == 2
    assert jobs[0].url == "https://upm.wd103.myworkdayjobs.com/en-US/careers/job/Espoo-Finland/Process-Engineer_R-10001"
    assert jobs[0].posted_date is None  # "Posted Today" has no absolute date
    assert jobs[0].description_snippet == "R-10001 | Engineering"
    assert jobs[0].portal == "workday-upm-careers"
    _assert_listing_shape(jobs)


def test_parse_lever_keeps_postings_with_any_finland_location():
    jobs = ats.parse_lever(_load_json("lever.json"), "Netlight", "netlight")
    # Stockholm posting kept because allLocations includes Helsinki; Berlin dropped.
    assert [j.title for j in jobs] == ["Java Developer", "UX Designer"]
    assert jobs[0].posted_date == "2025-12-02"
    assert jobs[0].employment_type == "full_time"
    assert jobs[1].employment_type == "part_time"
    assert jobs[0].portal == "lever-netlight"
    assert jobs[0].description_snippet == "Develop Java services for enterprise clients."
    _assert_listing_shape(jobs)


def test_parse_smartrecruiters_builds_public_url_and_filters():
    jobs = ats.parse_smartrecruiters(_load_json("smartrecruiters.json"), "AFRY", "afry")
    assert len(jobs) == 2
    assert jobs[0].url == "https://jobs.smartrecruiters.com/AFRY/744000165247129"
    assert jobs[0].location == "Vantaa, Uusimaa, Finland"
    assert jobs[0].posted_date == "2026-12-04"
    assert jobs[0].employment_type == "full-time"
    assert jobs[1].title == "Graduate Engineer"
    assert jobs[1].portal == "smartrecruiters-afry"
    _assert_listing_shape(jobs)


def test_parse_pagination_label():
    assert ats.parse_pagination_label("Results 1 – 25 of 52") == (1, 25, 52)
    assert ats.parse_pagination_label("Results 26-50 of 52") == (26, 50, 52)
    assert ats.parse_pagination_label("  Results 1 – 9 of 9 ") == (1, 9, 9)
    assert ats.parse_pagination_label("No results") is None
    assert ats.parse_pagination_label(None) is None


def test_parse_successfactors_filters_and_resolves_urls():
    html = _load_text("successfactors.html")
    base = "https://jobs.neste.com"
    jobs = ats.parse_successfactors(html, "Neste", "neste", base)
    assert len(jobs) == 2
    assert jobs[0].url == "https://jobs.neste.com/job/Espoo-Manager%2C-Business-Development/1455885800/"
    assert jobs[0].location == "Espoo, FI"
    assert jobs[0].posted_date == "2026-12-04"
    assert jobs[0].description_snippet == "Strategy & Business Development"
    assert jobs[1].title == "Laatupäällikkö"
    assert jobs[1].portal == "successfactors-neste"
    _assert_listing_shape(jobs)


def test_parse_successfactors_absolute_path_href_for_other_host():
    html = _load_text("successfactors.html").replace(
        'href="/job/Espoo-Manager', 'href="/Fortum/job/Espoo-Manager'
    )
    jobs = ats.parse_successfactors(html, "Fortum", "fortum", "https://jobs.fortum.com")
    assert jobs[0].url.startswith("https://jobs.fortum.com/Fortum/job/Espoo-Manager")


def _sf_row(href: str, title: str, loc: str) -> str:
    return (
        '<tr class="data-row"><td class="colTitle">'
        f'<span class="jobTitle"><a class="jobTitle-link" href="{href}">{title}</a></span>'
        f'<span class="jobLocation">{loc}</span>'
        '<span class="jobDate">4 Dec 2026</span>'
        "</td></tr>"
    )


def _sf_page(rows: list[str], label: str) -> str:
    return (
        "<html><body><table><tbody>" + "".join(rows) + "</tbody></table>"
        f'<span class="paginationLabel">{label}</span></body></html>'
    )


def test_fetch_successfactors_paginates_and_dedupes(monkeypatch):
    page1 = _sf_page(
        [
            _sf_row("/job/Espoo-A/1/", "Role A", "Espoo, FI"),
            _sf_row("/job/Espoo-B/2/", "Role B", "Espoo, FI"),
        ],
        "Results 1 – 2 of 3",
    )
    page2 = _sf_page(
        [
            _sf_row("/job/Espoo-B/2/", "Role B", "Espoo, FI"),  # duplicate across pages
            _sf_row("/job/Helsinki-C/3/", "Role C", "Helsinki, FI"),
            _sf_row("/job/Stockholm-D/4/", "Role D", "Stockholm, SE"),  # non-Finland, filtered
        ],
        "Results 3 – 5 of 5",
    )
    seen_starts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        assert request.url.path == "/search/"
        start = request.url.params["startrow"]
        seen_starts.append(start)
        return httpx.Response(200, text=page1 if start == "0" else page2)

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(models, "_robots_cache", {})
    monkeypatch.setattr(
        ats,
        "make_client",
        lambda timeout=15.0, respect_robots=False, **kw: PoliteClient(
            timeout=timeout, respect_robots=respect_robots, transport=transport, sleep=lambda s: None
        ),
    )
    jobs = ats.fetch_successfactors("Neste", "neste", "https://jobs.neste.com")
    # Page 2 starts after the 2 rows of page 1; stops because 4 raw rows >= total is not reached
    # before the 5 total, so it asks for startrow=5 next only if rows were returned.
    assert seen_starts[:2] == ["0", "2"]
    assert [j.title for j in jobs] == ["Role A", "Role B", "Role C"]
    assert len({j.url for j in jobs}) == 3


def test_pagination_label_parse_used_in_html():
    html = _load_text("successfactors.html")
    from bs4 import BeautifulSoup

    label = BeautifulSoup(html, "lxml").select_one(".paginationLabel").get_text(" ")
    assert ats.parse_pagination_label(label) == (1, 3, 3)


def test_all_ats_tasks_covers_every_family():
    names = [name for name, _ in ats.all_ats_tasks()]
    assert "teamtailor:columbia-road" in names
    assert "teamtailor:siili-solutions" in names
    assert "teamtailor:swappie" not in names
    assert "lever:netlight" in names
    assert "smartrecruiters:afry" in names
    assert "smartrecruiters:konecranes" in names
    assert "successfactors:neste" in names
    assert "successfactors:wartsila" in names
    assert "successfactors:vaisala" in names
    assert len(names) == len(set(names))
    assert len(names) == (
        len(ats.ASHBY_BOARDS)
        + len(ats.GREENHOUSE_BOARDS)
        + len(ats.TEAMTAILOR_RSS)
        + len(ats.WORKDAY_BOARDS)
        + len(ats.LEVER_BOARDS)
        + len(ats.SMARTRECRUITERS_BOARDS)
        + len(ats.SUCCESSFACTORS_BOARDS)
    )


def test_parse_successfactors_keeps_multi_location_rows_from_finland_search():
    html = _sf_page(
        [
            _sf_row("/job/Gdansk-A/1/", "Role A", "Gdańsk, PL, 80-309 +2 more…"),
            _sf_row("/job/Stockholm-B/2/", "Role B", "Stockholm, SE"),
        ],
        "Results 1 – 2 of 2",
    )
    jobs = ats.parse_successfactors(html, "Nordea", "nordea", "https://careers.nordea.com")
    assert [j.title for j in jobs] == ["Role A"]

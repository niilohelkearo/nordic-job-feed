"""Offline tests for the Finnish job board parsers (fixtures under tests/fixtures/boards)."""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

import pytest

from scrapers import finnish_boards as fb
from scrapers.models import RobotsDisallowed, make_client

FIX = Path(__file__).parent / "fixtures" / "boards"
KEYS = {
    "title", "company", "url", "location", "posted_date", "deadline",
    "employment_type", "portal", "source", "description_snippet",
}
ISO = re.compile(r"^\d{4}-\d{2}-\d{2}$")
TODAY = date(2026, 12, 5)


def read(name: str) -> str:
    return (FIX / name).read_text(encoding="utf-8")


def check_jobs(jobs, portal: str) -> None:
    assert len(jobs) > 0
    for j in jobs:
        d = j.to_dict()
        assert set(d) == KEYS
        assert d["source"] == "cli"
        assert d["portal"] == portal
        assert d["title"]
        assert d["url"].startswith("https://")
        for k in ("posted_date", "deadline"):
            assert d[k] is None or ISO.match(d[k])
    assert len({j.url for j in jobs}) == len(jobs)


def test_jobly():
    jobs = fb.parse_jobly_page(read("jobly.html"))
    check_jobs(jobs, "jobly")
    first = jobs[0].to_dict()
    assert first["title"] == "Trainee, Operations"
    assert first["company"] == "MANDATUM"
    assert first["posted_date"] == "2026-12-04"
    assert first["location"] == "Helsinki"
    assert first["url"] == "https://www.jobly.fi/tyopaikka/trainee-operations-2803496"


def test_thehub_listing_and_detail():
    jobs = fb.parse_thehub_listing(read("thehub_listing.html"))
    check_jobs(jobs, "thehub")
    first = jobs[0]
    assert first.title == "Account Executive"
    assert first.company == "SprintlyWorks"
    assert first.location == "Helsinki"
    assert first.url == "https://thehub.io/jobs/6b06f5af5f5d955d1a7ba6d5"
    enriched = fb.parse_thehub_detail(read("thehub_detail.html"), first)
    check_jobs([enriched], "thehub")
    assert enriched.posted_date == "2026-11-25"
    assert enriched.deadline == "2027-02-19"
    assert enriched.employment_type == "full_time"
    assert enriched.description_snippet and len(enriched.description_snippet) <= 600
    assert "<" not in enriched.description_snippet


def test_thehub_detail_without_jsonld_keeps_base():
    base = fb.parse_thehub_listing(read("thehub_listing.html"))[0]
    assert fb.parse_thehub_detail("<html></html>", base) is base


def test_academicwork():
    jobs = fb.parse_academicwork_page(read("academicwork.html"), today=TODAY)
    check_jobs(jobs, "academicwork")
    by_url = {j.url.rsplit("/", 1)[-1]: j for j in jobs}
    j = by_url["MN0OWI"]
    assert j.company == "Schneider Electric Finland Oy"
    assert j.location == "Espoo"
    assert j.employment_type == "Kokoaikainen, Vuokratoimeksianto"
    assert j.posted_date == "2026-12-04"  # "1 päivä sitten"
    # card without a client name falls back to the agency itself
    assert by_url["G3AVEJ"].company == "Academic Work"
    assert by_url["G3AVEJ"].location == "HELSINKI"


def test_relative_dates():
    assert fb.parse_relative_fi("3 päivää sitten", TODAY) == "2026-12-02"
    assert fb.parse_relative_fi("2 viikkoa sitten", TODAY) == "2026-11-21"
    assert fb.parse_relative_fi("5 tuntia sitten", TODAY) == "2026-12-05"
    assert fb.parse_relative_fi("Vuokratoimeksianto", TODAY) is None


def test_atalent_sitemap_and_job():
    urls = fb.parse_atalent_sitemap(read("atalent_sitemap.xml"))
    assert len(urls) == 3
    assert all(re.match(r"^https://atalent\.fi/fi/open-position/", u) for u in urls)
    assert urls[0].endswith("teosto-myyntineuvoja-401540")
    job = fb.parse_atalent_job(read("atalent_job.html"), urls[0])
    check_jobs([job], "atalent")
    d = job.to_dict()
    assert d["title"] == "Myyntineuvoja"
    assert d["company"] == "Teosto"
    assert d["location"] == "Espoo"
    assert d["posted_date"] == "2026-12-04"
    assert d["deadline"] == "2026-12-22"
    assert d["employment_type"] == "full_time, fixed_term"
    assert 0 < len(d["description_snippet"]) <= 600
    assert "<" not in d["description_snippet"]


def test_atalent_job_without_jsonld():
    assert fb.parse_atalent_job("<html></html>", "https://atalent.fi/fi/open-position/x-1") is None


def test_duunitori():
    jobs = fb.parse_duunitori_page(read("duunitori.html"), today=TODAY)
    check_jobs(jobs, "duunitori")
    assert len(jobs) == 2  # favourite-link card skipped
    a, b = jobs
    assert a.title == "Business Analyst Trainee"
    assert a.company == "Esimerkki Oy"
    assert a.location == "Helsinki"
    assert a.posted_date == "2026-12-04"
    assert a.description_snippet is None
    assert b.company == "Testi Group"  # from logo alt


def test_duunitori_year_inference():
    assert fb.parse_finnish_posted("Julkaistu 4.12.", TODAY) == "2026-12-04"
    assert fb.parse_finnish_posted("Julkaistu 5.12.", TODAY) == "2026-12-05"
    assert fb.parse_finnish_posted("Julkaistu 6.12.", TODAY) == "2025-12-06"  # future -> last year
    assert fb.parse_finnish_posted("Julkaistu 29.2.", date(2026, 3, 1)) is None  # not a valid date in either year
    assert fb.parse_finnish_posted("Julkaistu 4.12.2025", TODAY) == "2025-12-04"
    assert fb.parse_finnish_posted("Julkaistu tänään", TODAY) == "2026-12-05"
    assert fb.parse_finnish_posted("Julkaistu eilen", TODAY) == "2026-12-04"
    assert fb.parse_finnish_posted("", TODAY) is None


def test_duunitori_fetch_respects_robots(monkeypatch):
    """The fetcher must go through the robots-checking client (never bypass it)."""
    calls = {}
    real = fb.make_client

    def spy(*a, **kw):
        calls["respect_robots"] = kw.get("respect_robots")
        client = real(*a, **kw)
        client.check_robots = lambda url: (_ for _ in ()).throw(RobotsDisallowed(url))
        return client

    monkeypatch.setattr(fb, "make_client", spy)
    with pytest.raises(RobotsDisallowed):
        fb.fetch_duunitori()
    assert calls["respect_robots"] is True


def test_board_tasks_registered():
    names = [n for n, _ in fb.all_board_tasks()]
    assert "board:atalent" in names and len(names) == len(set(names))

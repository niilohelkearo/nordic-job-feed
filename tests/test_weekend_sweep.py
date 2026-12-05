"""Offline tests for the Duunitori search-index sweep (no Firecrawl calls)."""

from __future__ import annotations

import importlib.util
import json
from datetime import date
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "weekend_firecrawl_sweep",
    Path(__file__).resolve().parent.parent / "weekend_sweep" / "weekend_firecrawl_sweep.py",
)
sweep = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(sweep)

TODAY = date(2026, 12, 5)


def hit(url: str, title: str, description: str) -> dict:
    return {"url": url, "title": title, "description": description}


def test_parses_avoin_tyopaikka_snippet():
    row = sweep.parse_duunitori_hit(
        hit(
            "https://duunitori.fi/tyopaikat/tyo/legal-trainee-outokumpu-sotok-20771234",
            "Legal Trainee - Outokumpu - Työpaikat",
            "Avoin työpaikka: Legal Trainee - Outokumpu, Helsinki. Duunitorilla lisäksi yli 30 000 muuta avointa työpaikkaa. Lue lisää nyt!",
        ),
        TODAY,
    )
    assert row["title"] == "Legal Trainee"
    assert row["company"] == "Outokumpu"
    assert row["location"] == "Helsinki"
    assert row["source"] == "websearch"
    assert row["portal"] == "duunitori"
    assert tuple(row) == sweep.CONTRACT_KEYS


def test_company_with_slash_and_title_with_dash():
    row = sweep.parse_duunitori_hit(
        hit(
            "https://duunitori.fi/tyopaikat/tyo/trainee-sahkoprojektit-bilfinger-spor-2077",
            "Trainee - Sähköprojektit - Bilfinger Finland Oy - Työpaikat",
            "Avoin työpaikka: Trainee - Sähköprojektit - Bilfinger Finland Oy, Porvoo. Duunitorilla lisäksi yli 30 000 muuta avointa työpaikkaa.",
        ),
        TODAY,
    )
    assert row["title"] == "Trainee - Sähköprojektit"
    assert row["company"] == "Bilfinger Finland Oy"
    assert row["location"] == "Porvoo"


def test_title_fallback_without_avoin_snippet():
    row = sweep.parse_duunitori_hit(
        hit(
            "https://duunitori.fi/tyopaikat/tyo/trainee-group-accounting-fortum-sesp-1",
            "Trainee, Group Accounting - Fortum Oyj - Työpaikat",
            "We offer a flexible, part-time traineeship for approximately nine months, starting in February 2027.",
        ),
        TODAY,
    )
    assert (row["title"], row["company"], row["location"]) == ("Trainee, Group Accounting", "Fortum Oyj", "Finland")


@pytest.mark.parametrize(
    "description",
    [
        "Pahoittelut, haku tähän avoimeen työpaikkaan on päättynyt. Trainee Valion digitaalisen markkinoinnin tiimiin",
        "Helsinki Trainee. Helsingin kaupunki - Helsinki. Julkaistu 12.10. (Päättynyt 27.10.) € 2 311 €/kk.",
    ],
)
def test_closed_ads_are_dropped(description):
    assert sweep.parse_duunitori_hit(
        hit("https://duunitori.fi/tyopaikat/tyo/some-ad-123", "Some Trainee - X - Työpaikat", description), TODAY
    ) is None


@pytest.mark.parametrize(
    "url",
    [
        "https://www.google.com/goto?url=CAESiQEBxCJF1xqd",
        "https://duunitori.fi/tyopaikat?haku=trainee",
        "https://duunitori.fi/yritys/neste",
        "https://example.com/tyopaikat/tyo/x",
    ],
)
def test_non_ad_urls_are_dropped(url):
    assert sweep.parse_duunitori_hit(hit(url, "Trainee - X - Työpaikat", "Avoin työpaikka: Trainee - X, Helsinki."), TODAY) is None


def test_dates_and_query_strings():
    row = sweep.parse_duunitori_hit(
        hit(
            "https://duunitori.fi/tyopaikat/tyo/analyst-x-1?utm_source=x",
            "Analyst - X Oy - Työpaikat",
            "Analyst. X Oy - Espoo. Julkaistu 1.12. Haku päättyy 10.1.",
        ),
        TODAY,
    )
    assert row["url"] == "https://duunitori.fi/tyopaikat/tyo/analyst-x-1"
    assert row["posted_date"] == "2026-12-01"
    assert row["deadline"] == "2027-01-10"  # no year given and already passed this year -> next year


def test_truncated_search_title_is_cleaned():
    row = sweep.parse_duunitori_hit(
        hit(
            "https://duunitori.fi/tyopaikat/tyo/financial-data-engineering-1",
            "Financial Data Engineering / Business Data Analytics ...",
            "This is a paid, full-time traineeship of 6-12 months in Espoo.",
        ),
        TODAY,
    )
    assert row["title"] == "Financial Data Engineering / Business Data Analytics"
    assert row["company"] is None


def test_sweep_never_scrapes(monkeypatch):
    calls: list[list[str]] = []

    class Proc:
        returncode = 0
        stdout = '{"data": {"web": []}}'
        stderr = ""

    monkeypatch.setattr(sweep.subprocess, "run", lambda cmd, **kw: calls.append(cmd) or Proc())
    monkeypatch.setattr(sweep.shutil, "which", lambda name: "/bin/echo")
    sweep.sweep_duunitori(limit=10, tbs="qdr:m")
    assert len(calls) == len(sweep.DUUNITORI_QUERIES)
    for cmd in calls:
        assert "search" in cmd and "--scrape" not in cmd and "--no-highlights" in cmd


def test_site_name_suffix_is_not_a_company():
    row = sweep.parse_duunitori_hit(
        hit(
            "https://duunitori.fi/tyopaikat/tyo/raideliikenteen-harjoittelija-1",
            "Raideliikenteen sähkösuunnittelun harjoittelija. - Duunitori",
            "Haemme harjoittelijaa raideliikenteen sähkösuunnitteluun.",
        ),
        TODAY,
    )
    assert row["title"] == "Raideliikenteen sähkösuunnittelun harjoittelija"
    assert row["company"] is None


def test_load_queries_reads_default_json():
    duuni, wknd = sweep.load_queries()
    assert len(duuni) >= 4 and len(wknd) >= 3
    assert all(isinstance(t, str) and isinstance(q, str) for t, q in duuni + wknd)


def test_dry_run_exits_zero_without_running_firecrawl(monkeypatch, capsys):
    monkeypatch.setattr(sweep, "run_firecrawl_search", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not run")))
    assert sweep.main(["--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "[DRY-RUN]" in out


def test_weekend_dedupes_urls_and_writes_feed(monkeypatch, tmp_path):
    monkeypatch.setattr(
        sweep,
        "run_firecrawl_search",
        lambda q, **kw: [
            {"url": "https://example.fi/jobs/1", "title": "Strategy Intern", "description": "Helsinki"},
            {"url": "https://example.fi/jobs/1/", "title": "Strategy Intern", "description": "Duplicate trailing slash"},
        ],
    )
    monkeypatch.setattr(sweep, "SCRAPE_STATE", tmp_path / "missing_scrape_state.py")
    out_file = tmp_path / "weekend.json"
    assert sweep.main(["--only", "weekend", "--out", str(out_file)]) == 0
    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["total_results"] == 1


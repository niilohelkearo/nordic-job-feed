"""Offline tests for training/clean_corpus.py and training/collect_corpus.py (no network)."""

from __future__ import annotations

import json
from collections import Counter
from datetime import date
from pathlib import Path

import httpx
import pytest

from scrapers import models as scraper_models
from scrapers.models import PoliteClient
from training import clean_corpus as cc
from training import collect_corpus as col

TODAY = date(2026, 12, 5)


@pytest.fixture(autouse=True)
def _clear_robots_cache():
    scraper_models._robots_cache.clear()
    yield
    scraper_models._robots_cache.clear()


# --------------------------------------------------------------------------- HTML stripping

DIRTY_HTML = """<!DOCTYPE html><html><head><title>t</title>
<style>.x{color:red}</style><script>var secret_script = 1;</script></head>
<body>
<header><a href="/">SITE HEADER LOGO</a></header>
<nav><ul><li>NAVMENU Home</li><li>NAVMENU Jobs</li></ul></nav>
<div class="cookie-banner">COOKIEBANNER we use cookies</div>
<div id="gdpr-consent-modal">GDPRMODAL accept</div>
<main>
<!-- HTMLCOMMENT internal note -->
<h1>Analyst Trainee</h1>
<p>We are hiring<br>an analyst.</p>
<p style="display: none">HIDDENSTYLE text</p>
<p style="visibility:hidden">VISHIDDEN text</p>
<p style="opacity:0">OPACITYZERO text</p>
<p hidden>HIDDENATTR text</p>
<p aria-hidden="true">ARIAHIDDEN text</p>
<p>Zero​width‌‍⁠﻿ joined</p>
<ul><li>Excel skills</li><li>Good English</li></ul>
<form><input name="q">FORMTEXT</form>
<svg><text>SVGTEXT</text></svg><noscript>NOSCRIPTTEXT</noscript>
</main>
<footer>FOOTERTEXT copyright</footer>
</body></html>"""


def test_html_to_clean_text_strips_junk():
    text = cc.html_to_clean_text(DIRTY_HTML)
    for junk in ["SITE HEADER", "NAVMENU", "COOKIEBANNER", "GDPRMODAL", "HTMLCOMMENT", "HIDDENSTYLE",
                 "VISHIDDEN", "OPACITYZERO", "HIDDENATTR", "ARIAHIDDEN", "FORMTEXT", "SVGTEXT",
                 "NOSCRIPTTEXT", "FOOTERTEXT", "secret_script", "color:red"]:
        assert junk not in text, junk
    assert "Analyst Trainee" in text
    assert "Zerowidth joined" in text
    assert not any(ch in text for ch in "​‌‍⁠﻿")


def test_html_to_clean_text_keeps_structure_and_collapses_whitespace():
    text = cc.html_to_clean_text(DIRTY_HTML)
    assert "We are hiring\nan analyst." in text
    assert "- Excel skills\n- Good English" in text
    assert "  " not in text and "\n\n\n" not in text
    assert cc.html_to_clean_text("<p>a   b \t c</p>") == "a b c"


def test_cookie_class_on_body_does_not_delete_page():
    html = '<html><body class="cookie-consent-open"><p>Real posting content here</p></body></html>'
    assert "Real posting content" in cc.html_to_clean_text(html)


def test_main_only_prefers_main_container():
    html = "<body><div>SIDEBAR</div><main><p>Posting</p></main></body>"
    assert cc.html_to_clean_text(html, main_only=True) == "Posting"
    assert "SIDEBAR" in cc.html_to_clean_text(html)


def test_ui_chrome_lines_removed():
    assert cc.html_to_clean_text("<div>Back to jobs</div><p>Apply</p><p>Real text line</p>") == "Real text line"


# --------------------------------------------------------------------------- language

FI = [
    "Haemme innokasta harjoittelijaa tiimiimme Helsingissä. Työskentelet asiakkaiden kanssa ja vastaat raportoinnista.",
    "Sinulla on kokemusta myynnistä ja olet kiinnostunut kehittämään osaamistasi. Tarjoamme monipuolisia tehtäviä.",
    "Tehtävässä pääset työskentelemään kansainvälisessä ympäristössä, ja työ sisältää myös matkustamista.",
    "Hakemukset tulee lähettää viimeistään 14.2. ja valitut haastatellaan sen jälkeen. Meillä on hyvä työilmapiiri.",
    "Etsimme sairaanhoitajaa osastollemme. Työvuorot vaihtelevat ja palkka määräytyy työehtosopimuksen mukaan.",
]
EN = [
    "We are looking for a motivated analyst to join our team. You will work with clients and build financial models.",
    "The ideal candidate has strong communication skills and experience with Excel and SQL.",
    "As a trainee you will support the strategy team in market analysis and prepare executive presentations.",
    "Our company offers a flexible working environment, competitive salary and many opportunities for growth.",
    "Responsibilities include managing the supply chain and working across several teams to deliver results.",
]
SV = [
    "Vi söker en driven analytiker till vårt team i Stockholm. Du kommer att arbeta med kunder och ansvara för rapportering.",
    "Du har erfarenhet av försäljning och är intresserad av att utveckla din kompetens inom företaget.",
    "Vi erbjuder en spännande roll med goda möjligheter till utveckling och ett engagerat team som hjälper dig.",
    "Tjänsten innebär att du ansvarar för planering av produktionen och kontakter med våra leverantörer.",
    "Sista ansökningsdag är den 3 mars. Vi ser fram emot din ansökan och hoppas att du vill bli en del av oss.",
]


@pytest.mark.parametrize("text", FI)
def test_detect_fi(text):
    assert cc.detect_language(text) == "fi"


@pytest.mark.parametrize("text", EN)
def test_detect_en(text):
    assert cc.detect_language(text) == "en"


@pytest.mark.parametrize("text", SV)
def test_detect_sv(text):
    assert cc.detect_language(text) == "sv"


def test_detect_mixed_dominant_language():
    fi_dom = (FI[0] + " " + FI[1] + " " + FI[2] + " Requirements: Excel, English.")
    en_dom = (EN[0] + " " + EN[1] + " " + EN[2] + " Työpaikka sijaitsee Helsingissä.")
    assert cc.detect_language(fi_dom) == "fi"
    assert cc.detect_language(en_dom) == "en"


def test_detect_other_for_empty_or_unknown():
    assert cc.detect_language("") == "other"
    assert cc.detect_language("12345 !!!") == "other"
    assert cc.detect_language("Wir suchen einen Mitarbeiter für unser Team in Berlin und München.") == "other"


# --------------------------------------------------------------------------- deadlines


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Haku päättyy 14.2.2027 klo 16.00.", "2027-02-14"),
        ("Hakuaika päättyy 31.12.2026", "2026-12-31"),
        ("Lähetä hakemuksesi viimeistään 14. helmikuuta 2027.", "2027-02-14"),
        ("Hae viimeistään 28.2.2027!", "2027-02-28"),
        ("Hakuaika 1.2.-14.2.2027", "2027-02-14"),
        ("Apply by 14 Feb 2027", "2027-02-14"),
        ("Application deadline: 2027-03-01", "2027-03-01"),
        ("Deadline: February 14, 2027", "2027-02-14"),
        ("Please send your CV by 14 February 2027.", "2027-02-14"),
        ("Sista ansökningsdag 3 mars 2027", "2027-03-03"),
        ("Ansök senast 15 januari 2027", "2027-01-15"),
    ],
)
def test_extract_deadline_explicit_year(text, expected):
    assert cc.extract_deadline(text, TODAY) == expected


def test_extract_deadline_yearless_next_occurrence():
    assert cc.extract_deadline("Hae viimeistään 14.2.", TODAY) == "2027-02-14"
    assert cc.extract_deadline("Haku päättyy 20.12.", TODAY) == "2026-12-20"
    assert cc.extract_deadline("Apply by 5 December", TODAY) == "2026-12-05"  # today counts
    assert cc.extract_deadline("Apply by 4 December", TODAY) == "2027-12-04"


def test_extract_deadline_none():
    assert cc.extract_deadline("We offer free lunch and a great team.", TODAY) is None
    assert cc.extract_deadline("", TODAY) is None
    assert cc.extract_deadline("Hae viimeistään 31.2.2027", TODAY) is None  # impossible date


# --------------------------------------------------------------------------- doc_id / rows


def _row(**kw):
    base = dict(title="Analyst Trainee", company="Example Oy", location="Helsinki", portal="jobly",
                url="https://example.com/job/1", posted_date="2026-12-01", deadline=None,
                body="We are looking for a motivated analyst to join our team. " * 5)
    base.update(kw)
    return cc.build_corpus_row(**base)


def test_doc_id_stable_and_normalized():
    a = cc.make_doc_id("Analyst Trainee!", "Example  Oy", "body text")
    assert a == cc.make_doc_id("  analyst   trainee", "EXAMPLE OY.", "body text")
    assert len(a) == 16 and int(a, 16) >= 0
    assert a != cc.make_doc_id("Analyst Trainee", "Other Oy", "body text")
    # only the first 500 chars of the body count
    assert cc.make_doc_id("t", "c", "x" * 500 + "A") == cc.make_doc_id("t", "c", "x" * 500 + "B")


def test_merge_near_dedupe_and_drops_invalid(tmp_path):
    r1 = _row()
    r1_dup = _row(url="https://other.example/repost")  # same title/company/body -> same doc_id
    r2 = _row(title="Senior Engineer")
    bad = dict(r2, language="xx", doc_id="nothex")
    s1, s2 = tmp_path / "s1.jsonl", tmp_path / "s2.jsonl"
    s1.write_text("\n".join(json.dumps(r) for r in (r1, r2)) + "\n")
    s2.write_text("\n".join(json.dumps(r) for r in (r1_dup, bad)) + "\nnot json\n")
    out = tmp_path / "merged.jsonl"
    stats = cc.merge_shards([str(s1), str(s2)], str(out))
    assert stats["written"] == 2 and stats["duplicate"] == 1 and stats["invalid"] == 2
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert {r["title"] for r in rows} == {"Analyst Trainee", "Senior Engineer"}
    assert cc.corpus_stats([str(out)])["total_docs"] == 2


def test_stats_cli_output(tmp_path, capsys):
    p = tmp_path / "c.jsonl"
    p.write_text(json.dumps(_row()) + "\n")
    assert cc.main(["stats", str(p)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["total_docs"] == 1 and out["language"]["en"] == 1 and out["portal"] == {"jobly": 1}


def test_body_capped_on_word_boundary():
    row = _row(body=("lorem " * 2000))
    assert len(row["body_clean"]) <= 4000
    assert row["body_clean"].endswith("lorem")
    assert cc.validate_corpus_row(row) == []


# --------------------------------------------------------------------------- schema


def test_row_matches_contract_schema():
    row = _row(deadline="2027-02-14")
    assert list(row) == ["doc_id", "title", "company", "location", "language", "portal", "url",
                         "posted_date", "deadline", "body_clean"]
    assert cc.validate_corpus_row(row) == []
    assert row["language"] == "en"


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r.pop("deadline"),
        lambda r: r.update(extra=1),
        lambda r: r.update(doc_id="ABC"),
        lambda r: r.update(language="de"),
        lambda r: r.update(posted_date="01.12.2026"),
        lambda r: r.update(deadline="2026-13-01"),
        lambda r: r.update(body_clean=""),
        lambda r: r.update(body_clean="x" * 4001),
        lambda r: r.update(title=""),
        lambda r: r.update(company=5),
    ],
)
def test_validate_rejects_bad_rows(mutate):
    row = _row()
    mutate(row)
    assert cc.validate_corpus_row(row)


def test_validate_rejects_key_order():
    row = _row()
    reordered = {k: row[k] for k in reversed(list(row))}
    assert cc.validate_corpus_row(reordered)


# --------------------------------------------------------------------------- sharding


def _urls(n=2000):
    return [f"https://jobs.example.com/job/{i}" for i in range(n)]


def test_shard_deterministic_and_exactly_one():
    urls = _urls()
    n = 20
    shards = {u: [k for k in range(n) if col.in_shard(u, k, n)] for u in urls}
    assert all(len(v) == 1 for v in shards.values())
    assert all(col.shard_of(u, n) == col.shard_of(u, n) == shards[u][0] for u in urls)
    # known value pins the algorithm (sha256 of normalized url, first 12 hex chars) across machines
    import hashlib
    u = "https://jobs.example.com/job/42"
    assert col.shard_of(u, 20) == int(hashlib.sha256(u.encode()).hexdigest()[:12], 16) % 20


def test_shard_roughly_balanced():
    n = 20
    counts = Counter(col.shard_of(u, n) for u in _urls())
    assert set(counts) == set(range(n))
    assert min(counts.values()) > 100 * 0.6 and max(counts.values()) < 100 * 1.5


def test_shard_normalizes_url_noise():
    a = col.shard_of("https://Example.com/job/1/?utm_source=x#frag", 7)
    assert a == col.shard_of("https://example.com/job/1", 7)


def test_shard_arg_validation():
    col.validate_shard_args(0, 1)
    col.validate_shard_args(19, 20)
    for k, n in [(-1, 5), (5, 5), (0, 0)]:
        with pytest.raises(ValueError):
            col.validate_shard_args(k, n)
    assert col.main(["--from-feed", "x.json", "--shard-index", "5", "--num-shards", "5"]) == 2


# --------------------------------------------------------------------------- collection (mock transport)

JOB_HTML = """<html><head><title>Job</title></head><body>
<nav>NAVJUNK</nav><div class="cookie-notice">COOKIEJUNK</div>
<main><h1>Analyst Trainee</h1>
<p>We are looking for a motivated analyst to join our team in Helsinki. You will work with clients
and build financial models together with experienced colleagues. We offer a flexible working
environment, competitive salary and many opportunities for growth within our company.</p>
<p>Apply by 14 Feb 2027.</p></main></body></html>"""

JSONLD_HTML = """<html><body><script type="application/ld+json">%s</script><div id="app"></div></body></html>""" % json.dumps({
    "@type": "JobPosting", "title": "Data Analyst", "datePosted": "2026-12-01",
    "hiringOrganization": {"name": "Example Oy"},
    "jobLocation": {"address": {"addressLocality": "Espoo"}},
    "description": "&lt;p&gt;Haemme innokasta analyytikkoa tiimiimme. Työskentelet asiakkaiden kanssa ja "
                   "vastaat raportoinnista sekä kehität osaamistasi. Tarjoamme monipuolisia tehtäviä ja "
                   "hyvän työilmapiirin. Haku päättyy 20.12.2026.&lt;/p&gt;",
})


def _client(handler, requests=None):
    def wrapped(request: httpx.Request) -> httpx.Response:
        if requests is not None:
            requests.append(str(request.url))
        return handler(request)

    return PoliteClient(respect_robots=True, transport=httpx.MockTransport(wrapped), sleep=lambda s: None)


def _fetcher(client):
    return col.Fetcher(client, rps=1000.0, sleep=lambda s: None)


def _handler(request: httpx.Request) -> httpx.Response:
    path = request.url.path
    if path == "/robots.txt":
        if request.url.host == "blocked.example":
            return httpx.Response(200, text="User-agent: *\nDisallow: /")
        return httpx.Response(404)
    if path.startswith("/ok"):
        return httpx.Response(200, html=JOB_HTML) if False else httpx.Response(200, text=JOB_HTML, headers={"content-type": "text/html"})
    if path.startswith("/ld"):
        return httpx.Response(200, text=JSONLD_HTML, headers={"content-type": "text/html"})
    if path.startswith("/gone"):
        return httpx.Response(410)
    if path.startswith("/forbidden"):
        return httpx.Response(403)
    if path.startswith("/login"):
        return httpx.Response(200, text="<form><input type=password></form><p>Please sign in</p>")
    if path.startswith("/empty"):
        return httpx.Response(200, text="<html><body><div id=app></div></body></html>")
    return httpx.Response(404)


def _cands():
    return [
        col.Candidate("https://ok.example/ok/1", title="Analyst Trainee", company="Example Oy", portal="p1"),
        col.Candidate("https://ok.example/ld/2", portal="p2"),
        col.Candidate("https://ok.example/gone/3", title="Gone", portal="p1"),
        col.Candidate("https://ok.example/forbidden/4", title="Forb", portal="p1"),
        col.Candidate("https://ok.example/login/5", title="Login", portal="p1"),
        col.Candidate("https://ok.example/empty/6", title="Empty", portal="p1"),
        col.Candidate("https://blocked.example/ok/7", title="Blocked", portal="p3"),
        col.Candidate("https://ok.example/empty/8", title="Empty snippet", portal="p1", snippet="word " * 60),
    ]


def test_run_end_to_end_statuses_and_rows(tmp_path):
    out = tmp_path / "c.jsonl"
    ckpt = tmp_path / "c.ckpt"
    client = _client(_handler)
    stats = col.run(_cands(), out, ckpt, _fetcher(client), today=TODAY)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert all(cc.validate_corpus_row(r) == [] for r in rows)
    by_title = {r["title"]: r for r in rows}
    assert set(by_title) == {"Analyst Trainee", "Data Analyst", "Empty snippet"}
    page = by_title["Analyst Trainee"]
    assert "NAVJUNK" not in page["body_clean"] and "COOKIEJUNK" not in page["body_clean"]
    assert page["deadline"] == "2027-02-14" and page["language"] == "en"
    ld = by_title["Data Analyst"]
    assert ld["language"] == "fi" and ld["company"] == "Example Oy" and ld["location"] == "Espoo"
    assert ld["deadline"] == "2026-12-20" and ld["posted_date"] == "2026-12-01"
    assert "<p>" not in ld["body_clean"] and "&lt;" not in ld["body_clean"]
    reasons = {k: v for k, v in stats.counts.items() if k[0] != "ok"}
    assert reasons == {("skipped", "http_410"): 1, ("skipped", "http_403"): 1, ("skipped", "login_wall"): 1,
                       ("skipped", "no_body"): 1, ("skipped", "robots"): 1}
    assert stats.robots_hosts == {"blocked.example"}
    assert "blocked.example" in stats.summary() and "robots" in stats.summary()
    recs = [json.loads(line) for line in ckpt.read_text().splitlines()]
    assert len(recs) == len(_cands()) and {r["status"] for r in recs} == {"ok", "skipped"}


def test_robots_disallowed_host_never_fetched_and_logged(tmp_path, caplog):
    requests: list[str] = []
    client = _client(_handler, requests)
    cands = [col.Candidate("https://blocked.example/ok/1", title="X", portal="p")]
    stats = col.run(cands, tmp_path / "o.jsonl", tmp_path / "o.ckpt", _fetcher(client))
    assert stats.counts[("skipped", "robots")] == 1
    assert not any("/ok/1" in r for r in requests)
    assert (tmp_path / "o.jsonl").read_text() == ""


def test_board_listing_skips_robots_disallowed_board_dynamically(caplog):
    requests: list[str] = []

    def handler(request):
        if request.url.path == "/robots.txt":
            if request.url.host == "duunitori.fi":
                return httpx.Response(200, text="User-agent: *\nDisallow: /")
            return httpx.Response(404)
        return httpx.Response(200, text="<html></html>")

    client = _client(handler, requests)
    stats = col.Stats()
    with caplog.at_level("WARNING", logger="collect_corpus"):
        cands = col.collect_board_candidates(_fetcher(client), stats, max_pages=1, terms=["sales"])
    assert cands == []
    assert stats.robots_hosts == {"duunitori.fi"}
    assert any("SKIPPED duunitori" in r.message for r in caplog.records)
    assert not any("duunitori.fi/tyopaikat" in r for r in requests)
    assert any("jobly.fi/tyopaikat" in r for r in requests)  # other boards still fetched


def test_resume_skips_checkpointed_urls_and_appends(tmp_path):
    out, ckpt = tmp_path / "c.jsonl", tmp_path / "c.ckpt"
    cands = _cands()[:3]  # ok, ld, gone
    requests: list[str] = []
    client = _client(_handler, requests)
    col.run(cands[:1], out, ckpt, _fetcher(client), today=TODAY)
    assert len(out.read_text().splitlines()) == 1
    requests.clear()
    stats = col.run(cands, out, ckpt, _fetcher(client), resume=True, today=TODAY)
    fetched = [r for r in requests if not r.endswith("/robots.txt")]
    assert not any("/ok/1" in r for r in fetched)
    assert len(fetched) == 2
    assert stats.counts[("resumed", "already_in_checkpoint")] == 1
    titles = [json.loads(line)["title"] for line in out.read_text().splitlines()]
    assert sorted(titles) == ["Analyst Trainee", "Data Analyst"]  # appended, not overwritten
    # without --resume the output is overwritten
    col.run(cands[:1], out, ckpt, _fetcher(client), today=TODAY)
    assert len(out.read_text().splitlines()) == 1


def test_resume_retry_errors(tmp_path):
    out, ckpt = tmp_path / "c.jsonl", tmp_path / "c.ckpt"
    calls = {"n": 0}

    def flaky(request):
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        calls["n"] += 1
        return httpx.Response(418) if calls["n"] == 1 else httpx.Response(200, text=JOB_HTML)

    client = _client(flaky)
    cand = [col.Candidate("https://ok.example/ok/1", title="Analyst Trainee", portal="p")]
    s1 = col.run(cand, out, ckpt, _fetcher(client), today=TODAY)
    assert s1.counts[("error", "http_418")] == 1
    s2 = col.run(cand, out, ckpt, _fetcher(client), resume=True, today=TODAY)
    assert s2.counts[("resumed", "already_in_checkpoint")] == 1
    s3 = col.run(cand, out, ckpt, _fetcher(client), resume=True, retry_errors=True, today=TODAY)
    assert s3.counts[("ok", "ok")] == 1


def test_run_limit_and_sharding_partition(tmp_path):
    cands = [col.Candidate(f"https://ok.example/ok/{i}", title=f"Analyst Trainee {i}", portal="p") for i in range(30)]
    client = _client(_handler)
    seen: list[str] = []
    for k in range(3):
        out = tmp_path / f"s{k}.jsonl"
        col.run(cands, out, tmp_path / f"s{k}.ckpt", _fetcher(client), shard_index=k, num_shards=3, today=TODAY)
        seen += [json.loads(line)["url"] for line in out.read_text().splitlines()]
    assert sorted(seen) == sorted(c.url for c in cands)  # disjoint and complete
    out = tmp_path / "lim.jsonl"
    col.run(cands, out, tmp_path / "lim.ckpt", _fetcher(client), limit=4, today=TODAY)
    assert len(out.read_text().splitlines()) == 4


def test_dedupe_candidates_before_sharding():
    c = [col.Candidate("https://a.example/x?utm_source=1"), col.Candidate("https://a.example/x"),
         col.Candidate("https://a.example/y")]
    assert len(col.dedupe_candidates(c)) == 2


def test_fetcher_per_host_interval():
    t = {"now": 0.0}
    sleeps: list[float] = []

    def sleep(s):
        sleeps.append(s)
        t["now"] += s

    client = _client(_handler)
    f = col.Fetcher(client, rps=2.0, clock=lambda: t["now"], sleep=sleep)
    f.get("https://ok.example/ok/1")
    f.get("https://ok.example/ok/2")
    f.get("https://other.example/ok/3")
    assert sleeps == [pytest.approx(0.5)]  # only the 2nd request to the same host waits


def test_feed_candidates_loader(tmp_path):
    feed = tmp_path / "feed.json"
    feed.write_text(json.dumps({"results": [
        {"title": "T", "company": "C", "url": "https://x.example/1", "location": None, "posted_date": None,
         "deadline": None, "portal": "jobly", "description_snippet": "s"}]}))
    c = col.candidates_from_feed(str(feed))
    assert c[0].url == "https://x.example/1" and c[0].portal == "jobly" and c[0].snippet == "s"

"""Offline tests for the scaled (200) synthetic rubric generator."""
from __future__ import annotations

import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "training"))
import synthetic_profiles as sp  # noqa: E402

N = 200


@pytest.fixture(scope="module")
def ps():
    return sp.generate_profiles(7, N)


def _sched_types(md):
    s = md["schedule"]
    if "schedule_type" in md:
        return {md["schedule_type"]}
    out = set()
    if s["summer_only"]:
        out.add("summer_only")
    if s["max_parttime_hours_semester"]:
        out.add("parttime")
    if s["fulltime_from"]:
        out.add("fulltime_from")
    return out


def test_ids_unique_deterministic_and_prefix_stable(ps):
    ids = [p["profile_id"] for p in ps]
    assert len(ids) == N and len(set(ids)) == N
    assert ids[0] == "syn-01" and ids[24] == "syn-25" and ids[25] == "syn-26" and ids[99] == "syn-100" and ids[-1] == "syn-200"
    assert sp.generate_profiles(7, N) == ps
    assert ps[:25] == sp.generate_profiles(7, 25)
    assert sp.generate_profiles(7, 120) == ps[:120]
    assert sp.generate_profiles(8, N) != ps


def test_generation_is_fast():
    t = time.perf_counter()
    sp.generate_profiles(7, N)
    assert time.perf_counter() - t < 1.0


def test_metadata_structure_matches_original(ps):
    base = set(ps[0]["metadata"])
    for p in ps:
        md = p["metadata"]
        assert base <= set(md), p["profile_id"]
        assert set(md["schedule"]) == set(ps[0]["metadata"]["schedule"])
        assert set(md["languages"]) == {"fi", "en", "sv"}
        assert md["tracks"] and all(len(t["career_range"]) == 2 for t in md["tracks"])
        assert md["wide_open"] == (md["family"] == "wide_open")


def test_family_language_schedule_coverage(ps):
    gen = ps[25:]
    fams = Counter(p["metadata"]["family"] for p in gen)
    for fam in ("iem", "finance_pe", "consulting", "cs_ai", "operations", "supply_chain", "biotech", "marketing",
                "energy", "sales", "public_policy", "product_ux", "mixed", "wide_open"):
        assert fams[fam] >= 5, (fam, fams)
    gates = Counter(p["metadata"]["language_gate"] for p in gen)
    for g in ("FI+EN", "EN-only", "FI-only", "FI+EN+SV", "SV-required-ok"):
        assert gates[g] >= 8, (g, gates)
    assert sum(v for k, v in gates.items() if k.startswith("EN+FI-")) >= 15
    assert any(k.endswith("B1") for k in gates)
    sched = Counter(t for p in gen for t in _sched_types(p["metadata"]))
    for t in ("summer_only", "parttime", "fulltime_from", "thesis", "weekends_only", "flexible_no_shift"):
        assert sched[t] >= 8, (t, sched)
    hours = {p["metadata"]["schedule"]["max_parttime_hours_semester"] for p in gen} - {None}
    assert len(hours) >= 5
    cities = Counter(c for p in gen for c in p["metadata"]["locations"])
    for c in ("Oulu", "Turku", "Jyväskylä", "Lappeenranta", "Vaasa", "Kuopio", "Helsinki", "Espoo"):
        assert cities[c] >= 5, c
    kinds = Counter(p["metadata"]["location_kind"] for p in gen)
    assert {"remote_fi", "remote_eu", "relocation", "capital", "small"} <= set(kinds)
    stages = Counter(p["metadata"]["study_stage"].split(" ")[0] for p in gen)
    for st in ("1st-year", "final-year", "fresh", "exchange", "career-switcher"):
        assert stages[st] >= 5, (st, stages)


def test_wide_open_share(ps):
    share = sum(p["metadata"]["wide_open"] for p in ps) / len(ps)
    assert 0.15 <= share <= 0.35, share


def test_template_styles_and_formats(ps):
    gen = ps[25:]
    assert len({p["metadata"]["template_id"] for p in gen}) >= 5
    heads = {tuple(re.findall(r"^(?:#+ |\*\*)?([A-Za-z0-9 .,()&/:`⚠'-]+?)(?:\*\*|:)?$", p["rubric_markdown"], re.M)[:1]) for p in gen}
    assert len(heads) >= 5
    st = Counter(p["metadata"]["style"]["voice"] for p in gen)
    assert st["first_person"] > 20 and st["third_person"] > 20
    assert any(p["metadata"]["style"]["career_ranges"] == "words" and "career: very high" in p["rubric_markdown"] or
               "career: high" in p["rubric_markdown"] for p in gen)
    assert any("|---|" in p["rubric_markdown"] for p in gen)
    mixed_fi = [p for p in gen if p["metadata"]["style"]["mixed_fi"]]
    assert 0.05 <= len(mixed_fi) / len(gen) <= 0.2
    assert all(re.search(r"Sijainti|Ei vuorotyötä|kesätyö|Osa-aikatyö", p["rubric_markdown"]) for p in mixed_fi)
    sections = Counter("Score" in p["rubric_markdown"] or "Calibration" in p["rubric_markdown"] or "Bands" in p["rubric_markdown"]
                       or "Scoring" in p["rubric_markdown"] or "ANCHORS" in p["rubric_markdown"] or "Anchors" in p["rubric_markdown"]
                       or "Score bands" in p["rubric_markdown"] for p in gen)
    assert sections[False] >= 5  # some omit optional anchors


def test_length_spread_and_required_terms(ps):
    words = [len(p["rubric_markdown"].split()) for p in ps]
    assert min(words) < 300 and max(words) > 500
    for p in ps:
        md = p["rubric_markdown"]
        assert "interest_iem" in md and "requirements_match" in md and "career:" in md, p["profile_id"]
        if p["profile_id"] > "syn-25":
            assert "PASS" in md and "FAIL" in md, p["profile_id"]


def test_no_duplicate_or_near_duplicate_texts(ps):
    texts = [p["rubric_markdown"] for p in ps]
    assert len(set(texts)) == N

    def sh(t):
        w = t.lower().split()
        return {tuple(w[i:i + 5]) for i in range(len(w) - 4)}

    sets = [sh(t) for t in texts]
    rng = random.Random(0)
    pairs = [(i, j) for i in range(N) for j in range(i + 1, N)]
    for i, j in rng.sample(pairs, 2000):
        jac = len(sets[i] & sets[j]) / len(sets[i] | sets[j])
        assert jac < 0.8, (ps[i]["profile_id"], ps[j]["profile_id"], jac)


def test_text_metadata_consistency(ps):
    for p in ps:
        md, text = p["metadata"], p["rubric_markdown"]
        for c in md["locations"]:
            assert c in text, (p["profile_id"], c)
        gate, langs = md["language_gate"], md["languages"]
        if gate == "EN-only":
            assert "Finnish-required" in text or "needs Finnish" in text or "no Finnish" in text
        elif gate == "FI-only":
            assert "Finnish-only" in text or "Finnish only" in text
        elif gate.startswith("EN+FI-"):
            assert f"Finnish {langs['fi']}" in text
        elif gate == "FI+EN+SV":
            assert "Swedish" in text and md["swedish_required_ok"]
        elif gate == "SV-required-ok":
            assert "Swedish-required roles are explicitly fine" in text or "Swedish-required" in text
        s = md["schedule"]
        if s["max_parttime_hours_semester"]:
            assert f"{s['max_parttime_hours_semester']} h/week" in text, p["profile_id"]
        if s["fulltime_from"]:
            assert s["fulltime_from"] in text
        if s["summer_only"]:
            assert "Summer 2027" in text or "kesä" in text.lower()
        if s["no_shift_work"]:
            assert re.search(r"shift", text, re.I)
        if md.get("schedule_type") == "weekends_only":
            assert "weekend" in text.lower()
        for t in md["tracks"]:
            assert t["name"] in text


def test_privacy(ps):
    for p in ps:
        text = p["rubric_markdown"] + json.dumps(p["metadata"], ensure_ascii=False)
        assert not re.search(r"[\w.+-]+@[\w-]+\.\w+", text)
        assert not re.search(r"(\+358|\b0\d{1,2}[ -]?\d{3}[ -]?\d{3,4}\b)", text)
        assert not re.search(r"https?://|www\.|linkedin|github\.com", text, re.I)
        assert not re.search(r"\b[A-Z][a-z]+ [A-Z][a-z]+(nen|la|inen)\b", text)


def test_cli_count_200(tmp_path):
    out = tmp_path / "p.jsonl"
    assert sp.main(["--out", str(out), "--seed", "7", "--count", "200"]) == 0
    assert len(out.read_text().splitlines()) == 200
    with pytest.raises(ValueError):
        sp.generate_profiles(1, 0)

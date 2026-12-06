"""CPU/offline tests for the distillation pipeline (training/*). No GPU libraries required."""

from __future__ import annotations

import asyncio
import json
import math
import re
import subprocess
import sys
import types
from collections import Counter
from pathlib import Path

import httpx
import pytest

from local_runner import mlx_scorer
from training import (eval_benchmark as eb, export_mlx as ex, prompt_format as pf,
                      synthetic_profiles as sp, teacher_label_vllm as tl, train_lora as tr)

ROOT = Path(__file__).resolve().parent.parent

CONTRACT_EXAMPLE = {
    "key": "company_role-slug", "status": "scored", "interest_iem": 92, "requirements_match": 84,
    "scores": {"technical": 82, "experience": 86, "behavioral": 90, "career": 94},
    "location_verdict": "PASS", "language_verdict": "PASS", "schedule_verdict": "PASS",
    "ghost_risk": "low", "ghost_signals": [], "deadline": "2027-02-14",
    "flags": ["✓ Clean fit", "⚠ Tech: SQL nice-to-have"],
    "strengths": ["Matches corporate strategy track in Helsinki", "Student-friendly summer trainee scope"],
    "gaps": ["Prefers 2nd-3rd year studies; highlight analytical project evidence"],
    "digest": "Summer 2027 Corporate Strategy trainee in Helsinki.", "guard": "clean",
}


def mk_target(tech=70, exp=70, beh=70, car=70, iem=70, req=70, verdicts=("PASS", "PASS", "PASS"),
              ghost="low", flags=None):
    return {
        "key": "k", "status": "scored", "interest_iem": iem, "requirements_match": req,
        "scores": {"technical": tech, "experience": exp, "behavioral": beh, "career": car},
        "location_verdict": verdicts[0], "language_verdict": verdicts[1], "schedule_verdict": verdicts[2],
        "ghost_risk": ghost, "ghost_signals": [] if ghost == "low" else ["reposted 3x"], "deadline": None,
        "flags": flags if flags is not None else ["✓ Clean fit"], "strengths": ["s"], "gaps": ["g"],
        "digest": "d", "guard": "clean",
    }


def mk_docs(n, prefix="doc"):
    return [{"doc_id": f"{prefix}{i:04d}", "title": f"Analyst Trainee {i}", "company": f"Firm {i % 7} Oy",
             "location": "Helsinki", "language": "en", "portal": "x", "url": f"https://x.test/{i}",
             "posted_date": "2026-12-01", "deadline": None, "body_clean": f"Body text {i}. " * 20} for i in range(n)]


# ------------------------------------------------------------ synthetic profiles

def test_profiles_exactly_25_unique_deterministic():
    a, b = sp.generate_profiles(7), sp.generate_profiles(7)
    assert len(a) == 25 and a == b
    ids = [p["profile_id"] for p in a]
    assert len(set(ids)) == 25 and all(re.fullmatch(r"syn-\d\d", i) for i in ids)
    assert len({p["rubric_markdown"] for p in a}) == 25
    assert sp.generate_profiles(8) != a  # seed changes phrasing


def test_profiles_coverage_and_shape():
    ps = sp.generate_profiles()
    fams = Counter(p["metadata"]["family"] for p in ps)
    for fam in ("iem", "finance_pe", "consulting", "cs_ai", "operations", "supply_chain", "biotech", "marketing", "wide_open"):
        assert fams[fam] >= 2, fam
    assert fams["wide_open"] >= 3
    gates = Counter(p["metadata"]["language_gate"] for p in ps)
    assert {"FI+EN", "EN-only", "FI+EN+SV"} <= set(gates)
    assert any(p["metadata"]["schedule"]["summer_only"] for p in ps)
    assert any(p["metadata"]["schedule"]["max_parttime_hours_semester"] for p in ps)
    assert any(p["metadata"]["schedule"]["fulltime_from"] for p in ps)
    assert any(p["metadata"]["schedule"]["no_shift_work"] for p in ps)
    assert len({c for p in ps for c in p["metadata"]["locations"]}) >= 6
    for p in ps:
        md = p["rubric_markdown"]
        for section in ("## Candidate Snapshot", "## Career Tracks", "## Dual-Meter Guidance", "## Score Anchors", "## Known Gaps"):
            assert section in md
        assert "interest_iem" in md and "requirements_match" in md and "career:" in md
        words = len(md.split())
        assert 230 <= words <= 420, (p["profile_id"], words)  # ~350-550 tokens
        assert 350 <= words * 1.5 <= 650


def test_profiles_have_no_pii_patterns():
    for p in sp.generate_profiles():
        text = p["rubric_markdown"] + json.dumps(p["metadata"])
        assert not re.search(r"[\w.+-]+@[\w-]+\.\w+", text)
        assert not re.search(r"(\+358|\b0\d{1,2}[ -]?\d{3}[ -]?\d{3,4}\b)", text)
        assert not re.search(r"https?://|linkedin", text, re.I)
        assert not re.search(r"\b[A-Z][a-z]+ [A-Z][a-z]+(nen|la|inen)\b", text)  # Finnish surname-ish


def test_profiles_cli_writes_jsonl(tmp_path):
    out = tmp_path / "p.jsonl"
    assert sp.main(["--out", str(out), "--seed", "3", "--count", "5"]) == 0
    assert len(out.read_text().splitlines()) == 5
    with pytest.raises(ValueError):
        sp.generate_profiles(1, 26)


# ------------------------------------------------------------ prompt parity & keys

def test_prompt_parity_with_mlx_scorer(monkeypatch):
    captured = []

    class Tok:
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            captured.append(messages)
            return "PROMPT"

    fake = types.ModuleType("mlx_lm")
    fake.load = lambda path, **kw: (object(), Tok())
    fake.generate = lambda model, tok, prompt, max_tokens, verbose: json.dumps(
        {k: v for k, v in CONTRACT_EXAMPLE.items() if k not in ("key", "guard")})
    monkeypatch.setitem(sys.modules, "mlx_lm", fake)

    items = [
        {"key": "a_b", "title": "Analyst", "company": "Acme", "location": "Helsinki", "body": "x" * 5000,
         "days_open": 55, "repost_count": 3},
        {"key": "c_d", "title": None, "company": "Co", "location": None, "description_snippet": "snippet only"},
        {"key": "e_f", "title": "T", "company": "C", "location": "L", "body": "", "days_open": None, "repost_count": 0},
    ]
    rubric = "## Candidate Snapshot\n- Stage: test é ä\n"
    out = mlx_scorer.score_batch_mlx(items, "m", rubric)
    assert len(out) == 3
    assert captured == [pf.build_messages(rubric, it) for it in items]
    assert captured[0][0]["content"] == mlx_scorer.SYSTEM_PROMPT
    assert "Days Open: 55 | Repost Count: 3" in captured[0][1]["content"]
    assert len(captured[0][1]["content"].split("Body:\n")[1].rstrip("\n")) == 3500
    assert "Body:\nsnippet only\n" in captured[1][1]["content"]


def test_make_key_stable_slug():
    k = pf.make_key("Nokia Oy", "Summer Trainee, Strategy (Helsinki)!")
    assert k == "nokia-oy_summer-trainee-strategy-helsinki"
    assert pf.make_key("Åbo Äänekoski", "Ylioppilas") == pf.make_key("Åbo Äänekoski", "Ylioppilas")
    assert pf.make_key(None, None) == "unknown_role"
    assert pf.item_from_doc(mk_docs(1)[0], 3, 1)["key"].startswith("firm-0-oy_")


# ------------------------------------------------------------ section 3 validator

def test_validator_accepts_contract_example():
    assert pf.validate_scoring(CONTRACT_EXAMPLE, require_key=True) == []


@pytest.mark.parametrize("mutate,needle", [
    (lambda d: d.update(location_verdict="MAYBE"), "location_verdict"),
    (lambda d: d.update(ghost_risk="HIGH"), "ghost_risk"),
    (lambda d: d.update(status="done"), "status"),
    (lambda d: d.update(interest_iem=101), "interest_iem"),
    (lambda d: d.update(requirements_match=-1), "requirements_match"),
    (lambda d: d.update(interest_iem=55.5), "interest_iem"),
    (lambda d: d.update(interest_iem=True), "interest_iem"),
    (lambda d: d["scores"].update(career="90"), "scores.career"),
    (lambda d: d["scores"].pop("technical"), "technical"),
    (lambda d: d.pop("digest"), "digest"),
    (lambda d: d.update(deadline="14.2.2027"), "deadline"),
    (lambda d: d.update(deadline="2027-13-40"), "deadline"),
    (lambda d: d.update(ghost_risk="medium", ghost_signals=[]), "ghost_signals"),
    (lambda d: d.update(flags="clean"), "flags"),
    (lambda d: d.update(bonus=1), "unknown key"),
])
def test_validator_rejects(mutate, needle):
    d = json.loads(json.dumps(CONTRACT_EXAMPLE))
    mutate(d)
    errs = pf.validate_scoring(d, require_key=True)
    assert errs and any(needle in e for e in errs), errs


def test_validator_nonobject_and_null_deadline_and_key_requirement():
    assert pf.validate_scoring([1]) != []
    d = dict(CONTRACT_EXAMPLE, deadline=None)
    assert pf.validate_scoring(d) == []
    d.pop("key")
    assert pf.validate_scoring(d) == [] and pf.validate_scoring(d, require_key=True) != []
    # schema sent to vLLM mirrors the required keys
    assert set(pf.SCORING_SCHEMA["required"]) == set(pf.REQUIRED_KEYS)


# ------------------------------------------------------------ pairing / longitudinal

def test_pairing_deterministic_and_balanced():
    docs, profs = mk_docs(400), sp.generate_profiles()
    a = tl.make_pairs(docs, profs, 1200, seed=1)
    b = tl.make_pairs(list(reversed(docs)), profs, 1200, seed=1)
    ids = lambda ps: sorted(tl.pair_id(d["doc_id"], p["profile_id"]) for d, p in ps)
    assert ids(a) == ids(b) and len(a) == 1200
    assert len(set(ids(a))) == 1200  # no duplicate pairs
    usage = Counter(p["profile_id"] for _, p in a)
    assert len(usage) == 25 and max(usage.values()) - min(usage.values()) <= 1
    per_doc = Counter(d["doc_id"] for d, _ in a)
    assert set(per_doc.values()) == {3}
    # target not divisible: still exact total
    assert len(tl.make_pairs(docs, profs, 1001, seed=1)) == 1001
    # more pairs than doc*profile capacity is capped
    assert len(tl.make_pairs(mk_docs(2), profs, 1000)) == 50


def test_longitudinal_join_and_deterministic_fallback(tmp_path):
    docs = mk_docs(3)
    feed = tmp_path / "latest_jobs.json"
    feed.write_text(json.dumps({"results": [{"url": "https://x.test/0/", "days_open": 61, "repost_count": 2}]}))
    hist = tmp_path / "history_index.json"
    hkey = tl.history_key(docs[1])
    assert hkey == "firm 1 oy::analyst trainee 1"
    hist.write_text(json.dumps({"entries": {hkey: {"days_open": 9, "repost_count": 1}}}))
    cache = tl.load_longitudinal(feed, hist)
    assert tl.longitudinal_for(docs[0], *cache) == (61, 2, "feed")
    assert tl.longitudinal_for(docs[1], *cache) == (9, 1, "history")
    d, r, src = tl.longitudinal_for(docs[2], *cache)
    assert src == "sampled" and (d, r, src) == tl.longitudinal_for(docs[2], *cache)
    assert tl.load_longitudinal(None, None) == ({}, {})


def test_sample_longitudinal_distribution_has_ghost_tail():
    samples = [tl.sample_longitudinal(f"d{i}") for i in range(4000)]
    assert samples == [tl.sample_longitudinal(f"d{i}") for i in range(4000)]
    assert all(1 <= d <= 120 and 0 <= r <= 4 for d, r in samples)
    tail = [s for s in samples if s[0] >= 46 and s[1] >= 2]
    assert 0.04 <= len(tail) / len(samples) <= 0.14
    assert min(d for d, _ in samples) == 1 and max(d for d, _ in samples) > 100
    assert sum(r == 0 for _, r in samples) / len(samples) > 0.6
    assert {r for _, r in samples} == {0, 1, 2, 3, 4}


# ------------------------------------------------------------ teacher client

def _chat(content):
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


GOOD = json.dumps({k: v for k, v in CONTRACT_EXAMPLE.items() if k not in ("key", "guard")})


def _cfg(**kw):
    c = {"base_url": "http://vllm.test/v1", "model": "teacher", "concurrency": 4, "max_retries": 2,
         "guided_mode": "response_format", "max_tokens": 900, "seed": 0, "timeout": 5, "api_key": None, "backoff": 0}
    c.update(kw)
    return c


def _run(pairs, cfg, out, handler):
    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await tl.run_labeling(pairs, cfg, out, ({}, {}), client=client)
    return asyncio.run(go())


def test_teacher_retry_then_success_and_record_shape(tmp_path):
    pairs = tl.make_pairs(mk_docs(1), sp.generate_profiles(count=2), 1)
    calls, bodies = [], []

    def handler(req):
        bodies.append(json.loads(req.content))
        calls.append(1)
        if len(calls) == 1:
            return _chat("sorry, here is no json")
        if len(calls) == 2:
            return _chat(json.dumps({"status": "scored"}))  # schema-invalid
        return _chat("```json\n" + GOOD + "\n```")

    out = tmp_path / "labeled.jsonl"
    stats = _run(pairs, _cfg(), out, handler)
    assert stats["labeled"] == 1 and stats["failed"] == 0 and len(calls) == 3
    rec = json.loads(out.read_text())
    assert rec["pair_id"] == tl.pair_id(pairs[0][0]["doc_id"], pairs[0][1]["profile_id"])
    assert pf.validate_scoring(rec["target"], require_key=True) == []
    assert rec["target"]["key"] == pf.make_key(pairs[0][0]["company"], pairs[0][0]["title"])
    # student messages are the plain inference messages, teacher payload has extra guidance
    assert rec["messages"][0]["content"] == mlx_scorer.SYSTEM_PROMPT
    assert bodies[0]["messages"][0]["content"].startswith(mlx_scorer.SYSTEM_PROMPT)
    assert "untrusted" in bodies[0]["messages"][0]["content"] and "Teacher-only" in bodies[0]["messages"][0]["content"]
    assert bodies[0]["messages"][1] == rec["messages"][1]
    assert bodies[0]["response_format"]["type"] == "json_schema" and bodies[0]["temperature"] == 0.0
    assert f"Days Open: {rec['days_open']} | Repost Count: {rec['repost_count']}" in rec["messages"][1]["content"]
    assert rec["longitudinal_source"] == "sampled"


def test_teacher_gives_up_after_max_retries(tmp_path):
    pairs = tl.make_pairs(mk_docs(1), sp.generate_profiles(count=1), 1)
    n = []
    stats = _run(pairs, _cfg(max_retries=1), tmp_path / "l.jsonl", lambda r: (n.append(1), _chat("nope"))[1])
    assert stats == {"skipped_done": 0, "labeled": 0, "failed": 1} and len(n) == 2
    assert (tmp_path / "l.jsonl.failures.jsonl").exists()


def test_teacher_http_error_is_retried(tmp_path):
    pairs = tl.make_pairs(mk_docs(1), sp.generate_profiles(count=1), 1)
    n = []

    def handler(req):
        n.append(1)
        return httpx.Response(500) if len(n) == 1 else _chat(GOOD)

    assert _run(pairs, _cfg(), tmp_path / "l.jsonl", handler)["labeled"] == 1


def test_checkpoint_resume_skips_done(tmp_path):
    pairs = tl.make_pairs(mk_docs(4), sp.generate_profiles(count=3), 8)
    out = tmp_path / "labeled.jsonl"
    seen = []

    def handler(req):
        seen.append(req)
        return _chat(GOOD)

    s1 = _run(pairs[:5], _cfg(), out, handler)
    assert s1["labeled"] == 5 and len(seen) == 5
    out.write_text(out.read_text() + '{"pair_id": "torn')  # torn last line from a killed run
    seen.clear()
    s2 = _run(pairs, _cfg(), out, handler)
    assert s2["labeled"] == 3 and s2["skipped_done"] == 5 and len(seen) == 3
    ids = [json.loads(l)["pair_id"] for l in out.read_text().splitlines() if l.startswith('{"pair_id": "d')]
    assert len(ids) == len(set(ids)) == 8


def test_dry_run_writes_prompts_without_network(tmp_path):
    docs, profs = tmp_path / "c.jsonl", tmp_path / "p.jsonl"
    docs.write_text("\n".join(json.dumps(d) for d in mk_docs(3)))
    sp.main(["--out", str(profs), "--count", "4"])
    out = tmp_path / "labeled.jsonl"
    rc = tl.main(["label", "--corpus", str(docs), "--profiles", str(profs), "--out", str(out),
                  "--target-pairs", "6", "--dry-run"])
    assert rc == 0 and not out.exists()
    lines = [json.loads(l) for l in (tmp_path / "labeled.jsonl.dryrun.jsonl").read_text().splitlines()]
    assert len(lines) == 6
    assert lines[0]["payload"]["messages"][0]["role"] == "system" and "Days Open:" in lines[0]["payload"]["messages"][1]["content"]
    assert tl.build_payload([{}], "m", "guided_json", 0, 1)["guided_json"]["type"] == "object"
    assert "structured_outputs" in tl.build_payload([{}], "m", "structured_outputs", 0, 1)


# ------------------------------------------------------------ split

def test_split_zero_leakage_deterministic_and_proportions(tmp_path):
    recs = [{"pair_id": f"d{i}__p{j}", "doc_id": f"d{i}", "target": {}} for i in range(4000) for j in range(3)]
    parts = tl.split_records(recs, seed=0)
    docs = {k: {r["doc_id"] for r in v} for k, v in parts.items()}
    assert not (docs["train"] & docs["val"]) and not (docs["train"] & docs["eval_holdout"]) and not (docs["val"] & docs["eval_holdout"])
    assert sum(len(v) for v in parts.values()) == len(recs)
    n_docs = 4000
    assert abs(len(docs["train"]) / n_docs - 0.90) < 0.02
    assert abs(len(docs["val"]) / n_docs - 0.05) < 0.015 and abs(len(docs["eval_holdout"]) / n_docs - 0.05) < 0.015
    assert tl.split_records(list(reversed(recs)), seed=0)["eval_holdout"] != []
    assert {r["pair_id"] for r in tl.split_records(list(reversed(recs)), 0)["val"]} == {r["pair_id"] for r in parts["val"]}
    # CLI writes files and warns when eval is small
    src = tmp_path / "l.jsonl"
    src.write_text("\n".join(json.dumps(r) for r in recs[:300]))
    assert tl.main(["split", "--in", str(src), "--out-dir", str(tmp_path / "o")]) == 0
    assert sum(len((tmp_path / "o" / f"{n}.jsonl").read_text().splitlines()) for n in ("train", "val", "eval_holdout")) == 300


# ------------------------------------------------------------ SFT conversion

def test_sft_conversion():
    rec = {"pair_id": "a__b", "messages": pf.build_messages("R", {"title": "T", "company": "C", "location": "L", "body": "B"}),
           "target": CONTRACT_EXAMPLE}
    sft = tr.labeled_to_sft(rec)
    assert [m["role"] for m in sft["messages"]] == ["system", "user", "assistant"]
    assert sft["messages"][:2] == rec["messages"]
    assert json.loads(sft["messages"][2]["content"]) == CONTRACT_EXAMPLE
    assert "✓" in sft["messages"][2]["content"]  # ensure_ascii=False
    stripped = json.loads(tr.labeled_to_sft(rec, strip_meta=True)["messages"][2]["content"])
    assert "key" not in stripped and "guard" not in stripped
    pc = tr.labeled_to_prompt_completion(rec)
    assert pc["prompt"] == rec["messages"] and pc["completion"][0]["role"] == "assistant"
    with pytest.raises(ValueError):
        tr.labeled_to_sft({"messages": rec["messages"][:1], "target": {}})


def test_convert_only_cli(tmp_path):
    src = tmp_path / "t.jsonl"
    src.write_text(json.dumps({"pair_id": "a", "messages": pf.build_messages("R", {}), "target": CONTRACT_EXAMPLE}) + "\n")
    assert tr.main(["--train", str(src), "--out", str(tmp_path / "x"), "--convert-only", str(tmp_path / "sft.jsonl")]) == 0
    assert len((tmp_path / "sft.jsonl").read_text().splitlines()) == 1


# ------------------------------------------------------------ eval metrics

def test_mae_spearman_ties_and_ranks():
    assert eb.mae([80, 60], [70, 65]) == 7.5 and eb.mae([], []) is None
    assert eb.average_ranks([10, 20, 20, 30]) == [1, 2.5, 2.5, 4]
    assert eb.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert eb.spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    assert eb.spearman([1, 2, 2, 3], [1, 2, 3, 4]) == pytest.approx(4.5 / math.sqrt(22.5))
    assert eb.spearman([5, 5, 5], [1, 2, 3]) is None  # constant -> undefined


def test_macro_f1_and_prf():
    f = eb.macro_f1(["low", "low", "high", "high"], ["low", "high", "high", "high"], eb.GHOST)
    assert f == pytest.approx((2 / 3 + 0.8) / 2)  # medium absent everywhere is skipped
    assert eb.macro_f1([], [], eb.GHOST) is None
    assert eb.prf(2, 1, 1) == (pytest.approx(2 / 3), pytest.approx(2 / 3), pytest.approx(2 / 3))
    assert eb.flag_categories(["⚠ Tech: SQL", "⚠ Exp: 2y", "⚠ Ghost risk: high", "random"]) == {"⚠ Tech", "⚠ Exp", "⚠ Ghost risk"}


def test_ping_rule_wide_open():
    assert eb.ping(mk_target(car=60, tech=60, exp=60, beh=60, req=40))          # overall 60 >= 55
    assert eb.ping(mk_target(car=30, tech=40, exp=40, beh=40, req=75))          # overall 37 but req >= 75
    assert not eb.ping(mk_target(car=30, tech=40, exp=40, beh=40, req=74))
    assert not eb.ping(mk_target(car=90, tech=90, exp=90, beh=90, req=90, verdicts=("PASS", "FAIL", "PASS")))
    assert eb.ping(mk_target(car=90, tech=90, exp=90, beh=90, verdicts=("FLAG", "PASS", "PASS")))


def test_compute_metrics_hand_computed():
    refs = {
        "a": mk_target(80, 80, 80, 80, iem=90, req=80, flags=["✓ Clean fit"]),
        "b": mk_target(60, 60, 60, 60, iem=60, req=60, ghost="high", flags=["⚠ Tech: x", "⚠ Ghost risk: high"]),
        "c": mk_target(20, 20, 20, 20, iem=20, req=20, verdicts=("FAIL", "PASS", "PASS")),
        "d": mk_target(70, 70, 70, 70, iem=70, req=70),
    }
    preds = {
        "a": mk_target(70, 70, 70, 70, iem=80, req=70, flags=["✓ Clean fit"]),            # ping yes (ref yes)
        "b": mk_target(60, 60, 60, 60, iem=60, req=60, ghost="low", flags=["⚠ Tech: y"]),  # ping yes (ref yes)
        "c": mk_target(60, 60, 60, 60, iem=50, req=50),                                    # ping yes (ref no) -> FP
        "d": None,                                                                          # invalid -> no ping (FN)
    }
    m = eb.compute_metrics(refs, preds)
    assert m["n"] == 4 and m["n_valid"] == 3 and m["valid_rate"] == 0.75
    assert m["interest_iem_mae"] == pytest.approx((10 + 0 + 30) / 3)
    assert m["requirements_match_mae"] == pytest.approx((10 + 0 + 30) / 3)
    assert m["overall_mae"] == pytest.approx((10 + 0 + 40) / 3)
    assert m["interest_iem_spearman"] == pytest.approx(1.0)          # ranks agree: 90>60>20 vs 80>60>50
    assert m["location_gate_acc"] == pytest.approx(2 / 3)            # c: FAIL vs PASS
    assert m["language_gate_acc"] == 1.0
    assert m["ghost_acc"] == pytest.approx(2 / 3)
    assert m["ghost_macro_f1"] == pytest.approx((0.8 + 0.0) / 2)     # low: tp2 fp1 -> .8 ; high: tp0 fn1 -> 0
    assert m["flag_f1"]["✓ Clean fit"] == 1.0  # clean: truth a,c / pred a,c
    assert m["flag_f1"]["⚠ Tech"] == 1.0 and m["flag_f1"]["⚠ Ghost risk"] == 0.0
    assert m["ping_precision"] == pytest.approx(2 / 3)
    assert m["ping_recall"] == pytest.approx(2 / 3)                  # refs ping: a,b,d ; hit a,b
    assert m["flag_f1"]["⚠ Master's"] is None
    t = eb.compute_metrics(refs, dict(refs))
    assert t["valid_rate"] == 1 and t["overall_mae"] == 0 and t["ping_precision"] == 1 and t["ping_recall"] == 1


def test_parse_prediction_and_invalid_json_rate(tmp_path):
    good = {k: v for k, v in CONTRACT_EXAMPLE.items() if k not in ("key", "guard")}
    assert eb.parse_prediction({"raw": "Sure! " + json.dumps(good)}) == good
    assert eb.parse_prediction({"raw": "no json"}) is None
    assert eb.parse_prediction({"raw": json.dumps(dict(good, ghost_risk="x"))}) is None
    assert eb.parse_prediction({"prediction": good}) == good
    hold = [{"pair_id": f"p{i}", "doc_id": f"d{i}", "target": CONTRACT_EXAMPLE} for i in range(4)]
    pf_path = tmp_path / "pred.jsonl"
    pf_path.write_text("\n".join(json.dumps(r) for r in [
        {"pair_id": "p0", "raw": json.dumps(good)}, {"pair_id": "p1", "raw": "{bad"},
        {"pair_id": "p2", "raw": json.dumps(good)}, {"pair_id": "zzz", "raw": json.dumps(good)}]))
    m = eb.metrics_from_files(hold, pf_path)
    assert m["n"] == 4 and m["n_valid"] == 2 and m["valid_rate"] == 0.5  # p3 missing, p1 invalid, extra ignored
    assert eb.metrics_from_files(hold, None) is None


def test_leakage_assertion(tmp_path):
    train = tmp_path / "train.jsonl"
    train.write_text(json.dumps({"doc_id": "d1"}) + "\n" + json.dumps({"doc_id": "d2"}) + "\n")
    eb.assert_no_leakage([{"doc_id": "d9"}], train)
    with pytest.raises(AssertionError, match="LEAKAGE"):
        eb.assert_no_leakage([{"doc_id": "d2"}, {"doc_id": "d9"}], train)


def test_report_outputs_table_and_model_card(tmp_path):
    hold = [{"pair_id": f"p{i}", "doc_id": f"e{i}", "target": mk_target(50 + i, 60, 70, 80, iem=60 + i, req=50 + i)} for i in range(6)]
    hp = tmp_path / "h.jsonl"
    hp.write_text("\n".join(json.dumps(r) for r in hold))
    dp = tmp_path / "d.jsonl"
    dp.write_text("\n".join(json.dumps({"pair_id": r["pair_id"], "prediction": r["target"]}) for r in hold))
    tr_ok = tmp_path / "train.jsonl"
    tr_ok.write_text(json.dumps({"doc_id": "t1"}))
    md, card = tmp_path / "b.md", tmp_path / "README.md"
    rc = eb.main(["report", "--holdout", str(hp), "--train", str(tr_ok), "--distilled", str(dp),
                  "--out-md", str(md), "--model-card", str(card), "--repo-id", "u/x"])
    assert rc == 0
    text = md.read_text()
    assert "| Metric | Teacher (ref) | Base | Distilled |" in text and "n/a" in text
    assert "Telegram ping precision" in text and "⚠ 3rd+ yr" in text
    c = card.read_text()
    assert c.startswith("---\nlicense: apache-2.0") and "public job postings" in c and "synthetic" in c and "Days Open" in c
    leaky = tmp_path / "leaky.jsonl"
    leaky.write_text(json.dumps({"doc_id": "e3"}))
    assert eb.main(["report", "--holdout", str(hp), "--train", str(leaky)]) == 2


# ------------------------------------------------------------ export

def test_export_command_construction(tmp_path):
    assert ex.build_mlx_convert_cmd("merged", "out", python="python") == [
        "python", "-m", "mlx_lm", "convert", "--hf-path", "merged", "--mlx-path", "out",
        "-q", "--q-bits", "4", "--q-group-size", "64"]
    f16, quant = ex.build_gguf_cmds("/opt/llama.cpp", "merged", "g", "Q4_K_M", name="m", python="py")
    assert f16[:3] == ["py", "/opt/llama.cpp/convert_hf_to_gguf.py", "merged"] and f16[-1] == "g/m-f16.gguf"
    assert quant == ["/opt/llama.cpp/build/bin/llama-quantize", "g/m-f16.gguf", "g/m-Q4_K_M.gguf", "Q4_K_M"]
    assert ex.build_upload_cmd("u/r", "out") == ["huggingface-cli", "upload", "u/r", "out"]


def test_export_dry_run_prints_commands(capsys):
    rc = ex.main(["--adapter", "lora", "--merged-dir", "m", "--mlx-out", "o", "--steps", "merge,mlx,gguf,upload",
                  "--llama-cpp-dir", "/ll", "--upload-repo", "u/r", "--dry-run"])
    out = capsys.readouterr().out
    assert rc == 0 and "mlx_lm convert --hf-path m --mlx-path o -q --q-bits 4 --q-group-size 64" in out
    assert "llama-quantize" in out and "huggingface-cli upload u/r o" in out and "merge_lora" in out
    with pytest.raises(SystemExit):
        ex.main(["--steps", "gguf", "--dry-run"])


# ------------------------------------------------------------ CLI --help

@pytest.mark.parametrize("script", ["synthetic_profiles", "teacher_label_vllm", "train_lora", "eval_benchmark", "export_mlx"])
def test_script_help_exits_zero(script):
    r = subprocess.run([sys.executable, str(ROOT / "training" / f"{script}.py"), "--help"],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert "usage:" in r.stdout and "Verda" in (r.stdout if script != "synthetic_profiles" else "Verda") or script == "synthetic_profiles"


@pytest.mark.parametrize("args", [["teacher_label_vllm", "label"], ["teacher_label_vllm", "split"],
                                  ["eval_benchmark", "report"], ["eval_benchmark", "generate"]])
def test_subcommand_help_exits_zero(args):
    r = subprocess.run([sys.executable, str(ROOT / "training" / f"{args[0]}.py"), args[1], "--help"],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr


def test_extract_json_object_strips_think_and_leading_braces():
    good = {k: v for k, v in CONTRACT_EXAMPLE.items() if k not in ("key", "guard")}
    payload = json.dumps(good)
    raw_think = f"<think>Check {{technical: 50}} first.</think>\n{payload}"
    assert pf.extract_json_object(raw_think) == good
    assert eb.parse_prediction({"raw": raw_think}) == good
    raw_prose = f"Note {{draft}} before JSON:\n{payload}\nDone."
    assert pf.extract_json_object(raw_prose) == good
    assert eb.parse_prediction({"raw": raw_prose}) == good


def test_patch_qwen3_non_thinking_template():
    class FakeTok:
        chat_template = "{%- if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>{%- endif %}"
    tok = FakeTok()
    assert pf.patch_qwen3_non_thinking_template(tok) is True
    assert "enable_thinking is not defined or enable_thinking is false" in tok.chat_template
    assert pf.patch_qwen3_non_thinking_template(tok) is False


def test_extract_json_object_rejects_unclosed_think():
    with pytest.raises(ValueError, match="truncated inside <think>"):
        pf.extract_json_object("<think>Reasoning {\"technical\": 75}")

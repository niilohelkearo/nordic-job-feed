"""Offline tests for the max-quality distillation extras (self-consistency, unseen profiles,
two-teacher merge, active-learning round). vLLM is mocked with httpx.MockTransport."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from training import eval_benchmark as eb, prompt_format as pf, synthetic_profiles as sp, teacher_label_vllm as tl
from tests.test_training_pipeline import CONTRACT_EXAMPLE, mk_docs, mk_target

ROOT = Path(__file__).resolve().parent.parent


def body(**kw):
    t = mk_target(**kw)
    return {k: v for k, v in t.items() if k not in ("key", "guard")}


def chat(*objs):
    return httpx.Response(200, json={"choices": [{"message": {"content": o if isinstance(o, str) else json.dumps(o)}} for o in objs]})


def cfg(**kw):
    c = {"base_url": "http://vllm.test/v1", "model": "teacher", "concurrency": 4, "max_retries": 2,
         "guided_mode": "response_format", "max_tokens": 900, "seed": 0, "timeout": 5, "api_key": None, "backoff": 0}
    c.update(kw)
    return c


def run(pairs, c, out, handler):
    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await tl.run_labeling(pairs, c, out, ({}, {}), client=client)
    return asyncio.run(go())


def write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return path


def read(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


# ------------------------------------------------------- 1. self-consistency

def test_aggregate_math_votes_medoid_and_ghost():
    s1 = body(iem=60, req=50, tech=40, exp=50, beh=60, car=70, verdicts=("PASS", "PASS", "FAIL"), ghost="high")
    s2 = body(iem=70, req=61, tech=50, exp=61, beh=70, car=80, verdicts=("PASS", "FAIL", "PASS"), ghost="low")
    s3 = body(iem=81, req=70, tech=61, exp=70, beh=80, car=91, verdicts=("PASS", "FAIL", "PASS"), ghost="low")
    s1["digest"], s2["digest"], s3["digest"] = "d1", "d2", "d3"
    agg, meta = tl.aggregate_samples([s1, s2, s3], requested=3)
    assert agg["interest_iem"] == 70 and agg["requirements_match"] == 60  # round(70.33), round(60.33)
    assert agg["scores"] == {"technical": 50, "experience": 60, "behavioral": 70, "career": 80}
    assert agg["location_verdict"] == "PASS" and agg["language_verdict"] == "FAIL" and agg["schedule_verdict"] == "PASS"
    assert agg["ghost_risk"] == "low" and agg["ghost_signals"] == []
    assert agg["digest"] == "d2"  # medoid among samples matching the votes (s2, s3), nearest to the mean
    assert pf.validate_scoring(agg) == []
    assert meta["samples_requested"] == 3 and meta["samples_valid"] == 3
    assert meta["iem_std"] == pytest.approx(8.576, abs=0.01)
    assert meta["gate_agreement"] == pytest.approx(2 / 3, abs=1e-3) and meta["ghost_agreement"] == pytest.approx(2 / 3, abs=1e-3)
    assert meta["overall_std"] > 0 and meta["req_std"] > 0


def test_aggregate_cautious_tiebreak_and_ghost_consistency():
    a = body(verdicts=("PASS", "FLAG", "PASS"), ghost="medium")
    b = body(verdicts=("FAIL", "PASS", "PASS"), ghost="low")
    agg, meta = tl.aggregate_samples([a, b])
    assert agg["location_verdict"] == "FAIL" and agg["language_verdict"] == "FLAG"  # ties -> more cautious
    assert agg["ghost_risk"] == "medium" and agg["ghost_signals"]  # tie -> medium, signals from consistent sample
    assert pf.validate_scoring(agg) == []
    # expired beats scored on a tie
    e = dict(a, status="expired")
    assert tl.aggregate_samples([a, e])[0]["status"] == "expired"
    # medoid with empty signals must not be chosen when voted ghost != low
    c1 = body(ghost="high")
    c2 = body(ghost="high")
    c2["ghost_signals"] = ["only here"]
    c1["ghost_signals"] = ["x"]
    assert tl.aggregate_samples([c1, c2])[0]["ghost_signals"]


def test_label_n3_payload_and_record(tmp_path):
    pairs = tl.make_pairs(mk_docs(1), sp.generate_profiles(count=2), 1)
    seen = []

    def handler(req):
        seen.append(json.loads(req.content))
        return chat(body(iem=60), body(iem=70), body(iem=80))

    out = tmp_path / "l.jsonl"
    stats = run(pairs, cfg(samples=3, sample_temperature=0.7), out, handler)
    assert stats["labeled"] == 1 and len(seen) == 1
    assert seen[0]["n"] == 3 and seen[0]["temperature"] == 0.7
    rec = read(out)[0]
    assert rec["target"]["interest_iem"] == 70 and rec["teacher_model"] == "teacher"
    assert rec["label_meta"]["samples_valid"] == 3 and rec["label_meta"]["gate_agreement"] == 1.0
    assert rec["profile_holdout"] is False
    assert pf.validate_scoring(rec["target"], require_key=True) == []


def test_n1_payload_unchanged(tmp_path):
    pairs = tl.make_pairs(mk_docs(1), sp.generate_profiles(count=1), 1)
    seen = []
    run(pairs, cfg(), tmp_path / "l.jsonl", lambda r: (seen.append(json.loads(r.content)), chat(body()))[1])
    assert "n" not in seen[0] and seen[0]["temperature"] == 0.0


def test_min_valid_accepts_partial_then_retries(tmp_path):
    pairs = tl.make_pairs(mk_docs(1), sp.generate_profiles(count=1), 1)
    calls = []

    def handler(req):
        calls.append(1)
        if len(calls) == 1:  # 1/3 valid < ceil(3/2)=2 -> retry
            return chat(body(iem=60), "garbage", {"status": "scored"})
        return chat(body(iem=60), body(iem=80), "garbage")  # 2/3 valid -> accepted

    out = tmp_path / "l.jsonl"
    stats = run(pairs, cfg(samples=3), out, handler)
    rec = read(out)[0]
    assert stats["labeled"] == 1 and len(calls) == 2
    assert rec["label_meta"]["samples_valid"] == 2 and rec["label_meta"]["samples_requested"] == 3
    assert rec["target"]["interest_iem"] == 70
    # explicit min-valid=3 rejects 2/3 forever
    out2 = tmp_path / "l2.jsonl"
    stats = run(pairs, cfg(samples=3, min_valid=3, max_retries=1), out2, lambda r: chat(body(), body(), "x"))
    assert stats["failed"] == 1


def test_split_filters_noisy_but_never_eval_holdout(tmp_path):
    recs = []
    for i in range(3000):
        noisy = i % 2 == 0
        recs.append({"pair_id": f"d{i}__p", "doc_id": f"d{i}", "profile_id": "syn-01", "target": {},
                     "label_meta": {"iem_std": 20.0 if noisy else 1.0, "req_std": 1.0, "overall_std": 1.0,
                                    "gate_agreement": 0.33 if noisy else 1.0}})
    inp = write_jsonl(tmp_path / "in.jsonl", recs)
    base = tmp_path / "base"
    tl.main(["split", "--in", str(inp), "--out-dir", str(base)])
    out = tmp_path / "f"
    tl.main(["split", "--in", str(inp), "--out-dir", str(out), "--max-score-std", "5", "--min-gate-agreement", "0.5"])
    for name in ("train", "val"):
        got = read(out / f"{name}.jsonl")
        assert got and all(r["label_meta"]["iem_std"] == 1.0 for r in got)
        assert len(got) < len(read(base / f"{name}.jsonl"))
    assert read(out / "eval_holdout.jsonl") == read(base / "eval_holdout.jsonl")
    assert any(r["label_meta"]["iem_std"] == 20.0 for r in read(out / "eval_holdout.jsonl"))


# ----------------------------------------------------- 2. unseen profiles

def big_docs(n=400):
    return mk_docs(n)


def test_holdout_profiles_pairing_rules():
    docs, profs = big_docs(), sp.generate_profiles(count=10)
    hold = set(tl.select_holdout_profiles(profs, 3, seed=5))
    assert len(hold) == 3 and hold == set(tl.select_holdout_profiles(profs, 3, seed=5))
    plain = tl.make_pairs(docs, [p for p in profs if p["profile_id"] not in hold], 800, seed=5)
    pairs = tl.make_pairs(docs, profs, 800, seed=5, holdout_profiles=hold)
    for d, p in pairs:
        if p["profile_id"] in hold:
            assert tl.split_name(d["doc_id"], 5) == "eval_holdout"
    assert any(p["profile_id"] in hold for _, p in pairs)
    regular = [(d["doc_id"], p["profile_id"]) for d, p in pairs if p["profile_id"] not in hold]
    assert regular == [(d["doc_id"], p["profile_id"]) for d, p in plain]  # per-doc budgets preserved
    n_eval = sum(tl.split_name(d["doc_id"], 5) == "eval_holdout" for d in docs)
    assert sum(p["profile_id"] in hold for _, p in pairs) == n_eval * 3
    assert tl.make_pairs(docs, profs, 800, seed=5) == tl.make_pairs(docs, profs, 800, seed=5, holdout_profiles=None)


def test_holdout_end_to_end_label_and_split(tmp_path):
    docs, profs = write_jsonl(tmp_path / "c.jsonl", big_docs()), tmp_path / "p.jsonl"
    sp.main(["--out", str(profs), "--count", "8"])
    out = tmp_path / "labeled.jsonl"
    assert tl.main(["label", "--corpus", str(docs), "--profiles", str(profs), "--out", str(out), "--target-pairs", "800",
                    "--holdout-profiles", "2", "--dry-run"]) == 0
    side = json.loads((tmp_path / "labeled.jsonl.holdout_profiles.json").read_text())
    assert len(side["profile_ids"]) == 2
    # label for real with a mocked teacher by building records through label_one
    hold = set(side["profile_ids"])
    pairs = tl.make_pairs(tl.load_corpus(docs), tl.read_jsonl(profs), 800, 0, holdout_profiles=hold)
    run(pairs, cfg(holdout_ids=hold), out, lambda r: chat(body()))
    recs = read(out)
    assert {r["profile_id"] for r in recs if r["profile_holdout"]} == hold
    assert tl.main(["split", "--in", str(out), "--out-dir", str(tmp_path / "s")]) == 0
    unseen = read(tmp_path / "s" / "eval_unseen_profiles.jsonl")
    assert unseen and all(r["profile_id"] in hold and r["profile_holdout"] for r in unseen)
    for name in ("train", "val", "eval_holdout"):
        assert not any(r["profile_id"] in hold for r in read(tmp_path / "s" / f"{name}.jsonl"))
    # a holdout profile on a train doc is rejected
    bad = recs[0] | {"profile_holdout": True, "doc_id": next(d["doc_id"] for d in big_docs() if tl.split_name(d["doc_id"]) == "train")}
    write_jsonl(tmp_path / "bad.jsonl", [bad])
    with pytest.raises(AssertionError):
        tl.main(["split", "--in", str(tmp_path / "bad.jsonl"), "--out-dir", str(tmp_path / "s2")])


# --------------------------------------------------------- 3. merge-teachers

def test_merge_teachers(tmp_path):
    def rec(pid, model, **kw):
        return {"pair_id": pid, "doc_id": pid.split("__")[0], "profile_id": "syn-01", "teacher_model": model,
                "messages": [], "target": mk_target(**kw)}

    a = [rec("d1__p", "A", iem=60, req=60, tech=40), rec("d2__p", "A", iem=60, req=60), rec("d3__p", "A", iem=50, req=50),
         rec("d4__p", "A", iem=50, req=50), rec("d5__p", "A")]
    b = [rec("d1__p", "B", iem=71, req=65, tech=50), rec("d2__p", "B", iem=60, req=60, verdicts=("FAIL", "PASS", "PASS")),
         rec("d3__p", "B", iem=70, req=50), rec("d4__p", "B", iem=50, req=50)]
    b[3]["target"]["status"] = "bogus"
    pa, pb = write_jsonl(tmp_path / "a.jsonl", a), write_jsonl(tmp_path / "b.jsonl", b)
    out = tmp_path / "m.jsonl"
    assert tl.main(["merge-teachers", "--a", str(pa), "--b", str(pb), "--out", str(out), "--max-meter-diff", "15"]) == 0
    merged = read(out)
    assert [m["pair_id"] for m in merged] == ["d1__p"]  # d2 gate mismatch, d3 diff 20, d4 invalid, d5 missing in B
    m = merged[0]
    assert m["target"]["interest_iem"] == 66 and m["target"]["requirements_match"] == 63
    assert m["target"]["scores"]["technical"] == 45
    assert m["label_meta"]["teachers"] == ["A", "B"] and m["teacher_model"] == "A+B"
    assert pf.validate_scoring(m["target"], require_key=True) == []


# ------------------------------------------------- 4. active learning round

def test_candidates_rules(tmp_path):
    docs, profs = big_docs(), sp.generate_profiles(count=6)
    hold = set(tl.select_holdout_profiles(profs, 2))
    exclude = {tl.pair_id(d["doc_id"], profs[0]["profile_id"]) for d in docs}
    cands = tl.make_candidates(docs, profs, exclude, per_doc=2, split="train", holdout=hold)
    assert cands
    ids = [tl.pair_id(d["doc_id"], p["profile_id"]) for d, p in cands]
    assert len(set(ids)) == len(ids) and not (set(ids) & exclude)
    assert all(tl.split_name(d["doc_id"]) == "train" and p["profile_id"] not in hold for d, p in cands)
    from collections import Counter
    assert set(Counter(d["doc_id"] for d, _ in cands).values()) == {2}

    # CLI shape == eval_benchmark.generate input
    cp, pp = write_jsonl(tmp_path / "c.jsonl", docs), tmp_path / "p.jsonl"
    sp.main(["--out", str(pp), "--count", "6"])
    lab = write_jsonl(tmp_path / "lab.jsonl", [{"pair_id": i} for i in list(exclude)[:5]])
    out = tmp_path / "cand.jsonl"
    assert tl.main(["candidates", "--corpus", str(cp), "--profiles", str(pp), "--exclude", str(lab), "--per-doc", "1",
                    "--out", str(out)]) == 0
    r = read(out)[0]
    assert {"pair_id", "doc_id", "profile_id", "days_open", "repost_count", "messages"} <= set(r)
    assert r["messages"][0]["role"] == "system" and f"Days Open: {r['days_open']}" in r["messages"][1]["content"]


def test_disagreement_ranking_incl_invalid(tmp_path):
    base = mk_target()
    def p(**kw):
        return {"prediction": mk_target(**kw)}
    a = {"x__p": p(), "y__p": p(), "z__p": p(), "w__p": p(), "v__p": {"raw": "junk"}}
    b = {"x__p": p(iem=75),                                   # 5 + 0 = 5? iem 70->75 -> 5
         "y__p": p(verdicts=("FAIL", "FAIL", "PASS")),         # 50
         "z__p": p(ghost="high"),                              # 25
         "w__p": {"raw": "junk"},                              # 50 (invalid)
         "v__p": {"raw": "junk"}}                              # both invalid -> 50
    assert eb.disagreement_score(base, mk_target(iem=75, req=80)) == 15
    pa = write_jsonl(tmp_path / "a.jsonl", [{"pair_id": k, **v} for k, v in a.items()])
    pb = write_jsonl(tmp_path / "b.jsonl", [{"pair_id": k, **v} for k, v in b.items()])
    cands = write_jsonl(tmp_path / "cand.jsonl", [{"pair_id": k, "doc_id": k.split("__")[0], "profile_id": "p",
                                                    "messages": [{"role": "user", "content": k}]} for k in a])
    out = tmp_path / "hard.jsonl"
    assert eb.main(["disagreement", "--a", str(pa), "--b", str(pb), "--top", "4", "--out", str(out),
                    "--candidates", str(cands)]) == 0
    got = read(out)
    assert [r["pair_id"] for r in got] == ["v__p", "w__p", "y__p", "z__p"]  # 50,50 (tie by id), 50, 25
    assert got[0]["messages"][0]["content"] == "v__p" and got[3]["disagreement"] == 25


def test_label_pairs_file_labels_exactly_listed_and_resumes(tmp_path):
    docs = mk_docs(5)
    cp, pp = write_jsonl(tmp_path / "c.jsonl", docs), tmp_path / "p.jsonl"
    sp.main(["--out", str(pp), "--count", "4"])
    profs = tl.read_jsonl(pp)
    listed = [{"pair_id": tl.pair_id(docs[i]["doc_id"], profs[i % 4]["profile_id"]), "doc_id": docs[i]["doc_id"],
               "profile_id": profs[i % 4]["profile_id"], "days_open": 99, "repost_count": 3} for i in (0, 2, 4)]
    pf_path = write_jsonl(tmp_path / "hard.jsonl", listed)
    out = tmp_path / "labeled.jsonl"
    args = ["label", "--corpus", str(cp), "--profiles", str(pp), "--out", str(out), "--pairs-file", str(pf_path)]
    calls = []

    async def fake_run(pairs, c, out_path, long_cache, client=None):
        # drive the real labeler with a mock transport
        async def go():
            async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: (calls.append(1), chat(body()))[1])) as cl:
                return await real(pairs, c, out_path, long_cache, client=cl)
        return await go()

    real = tl.run_labeling
    tl.run_labeling = fake_run
    try:
        assert tl.main(args) == 0
        first = read(out)
        assert sorted(r["pair_id"] for r in first) == sorted(r["pair_id"] for r in listed) and len(calls) == 3
        assert all(r["days_open"] == 99 and r["repost_count"] == 3 for r in first)
        listed2 = listed + [{"pair_id": "x", "doc_id": docs[1]["doc_id"], "profile_id": profs[0]["profile_id"]}]
        write_jsonl(pf_path, listed2)
        assert tl.main(args) == 0
    finally:
        tl.run_labeling = real
    assert len(calls) == 4 and len(read(out)) == 4  # only the new pair labeled; appended


# ------------------------------------------------------------------ report

def test_report_unseen_and_multiple_distilled(tmp_path):
    hold = [{"pair_id": f"p{i}", "doc_id": f"e{i}", "target": mk_target(50 + i, iem=60 + i)} for i in range(4)]
    unseen = [{"pair_id": f"u{i}", "doc_id": f"e{i}", "target": mk_target(40 + i, iem=55 + i)} for i in range(3)]
    hp, up = write_jsonl(tmp_path / "h.jsonl", hold), write_jsonl(tmp_path / "u.jsonl", unseen)

    def preds(name, rows):
        return write_jsonl(tmp_path / name, [{"pair_id": r["pair_id"], "prediction": r["target"]} for r in rows])

    d1, d2, u1, u2 = preds("d1.jsonl", hold), preds("d2.jsonl", hold[:2]), preds("u1.jsonl", unseen), preds("u2.jsonl", unseen)
    md, card, js = tmp_path / "b.md", tmp_path / "R.md", tmp_path / "b.json"
    rc = eb.main(["report", "--holdout", str(hp), "--holdout-unseen", str(up), "--base-unseen", str(u2),
                  "--distilled", f"small={d1}", "--distilled", f"big={d2}",
                  "--distilled-unseen", f"small={u1}", "--distilled-unseen", f"big={u2}",
                  "--out-md", str(md), "--model-card", str(card), "--out-json", str(js)])
    assert rc == 0
    text = md.read_text()
    assert "Unseen rubrics" in text and text.count("| Metric | Teacher (ref) | Base | small | big |") == 2
    assert "Unseen rubrics" in card.read_text()
    assert set(json.loads(js.read_text())) == {"seen", "unseen"}
    # old single bare --distilled still works and adds no unseen section
    rc = eb.main(["report", "--holdout", str(hp), "--distilled", str(d1), "--out-md", str(md)])
    assert rc == 0 and "Unseen" not in md.read_text() and "| Distilled |" in md.read_text()
    # bare unseen paths pair with --distilled by position
    eb.main(["report", "--holdout", str(hp), "--holdout-unseen", str(up), "--distilled", str(d1),
             "--distilled-unseen", str(u1), "--out-md", str(md)])
    assert md.read_text().count("| Metric | Teacher (ref) | Base | Distilled |") == 2


# --------------------------------------------------------------------- CLI

@pytest.mark.parametrize("args", [["teacher_label_vllm", s] for s in ("label", "split", "merge-teachers", "candidates")]
                         + [["eval_benchmark", s] for s in ("report", "generate", "disagreement")])
def test_subcommand_help_exits_zero(args):
    r = subprocess.run([sys.executable, str(ROOT / "training" / f"{args[0]}.py"), args[1], "--help"],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr

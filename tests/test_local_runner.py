"""Unit tests for local_runner (prefilter, LinkedIn alerts, Telegram digest, MLX validation)."""

from __future__ import annotations

from datetime import date, timedelta

from local_runner.linkedin_alerts import parse_alert_text, resolve_canonical_urls
from local_runner.mlx_scorer import validate_and_normalize_prediction
from local_runner.prefilter import evaluate_prefilter
from local_runner.telegram_digest import build_message, split_telegram_messages


def test_prefilter_gates_and_rescues():
    # Rescues early-career roles even if 'Team Lead' appears
    keep, reason = evaluate_prefilter({"title": "Sales Team Leader Trainee", "location": "Helsinki"})
    assert keep and reason is None

    # Drops non-early-career senior roles
    keep, reason = evaluate_prefilter({"title": "Senior Principal Architect", "location": "Helsinki"})
    assert not keep and "senior" in (reason or "")

    # Drops Swedish postings
    keep, reason = evaluate_prefilter({"title": "Redovisningsekonom söker", "location": "Helsinki"})
    assert not keep and "swedish" in (reason or "")

    # Drops specialized building CAD
    keep, reason = evaluate_prefilter({"title": "Sähkösuunnittelun harjoittelija", "location": "Tampere"})
    assert not keep and "cad" in (reason or "")


def test_linkedin_alerts_parse_and_resolve():
    html = """
    <html><body>
      <a href="https://www.linkedin.com/comm/jobs/view/4123456789/?trackingId=abc">Strategy Trainee</a>
      <span>UPM</span> | <span>Helsinki, Finland</span>
    </body></html>
    """
    alerts = parse_alert_text(html, received_date="2026-12-05")
    assert len(alerts) == 1
    assert alerts[0]["url"] == "https://www.linkedin.com/jobs/view/4123456789/"
    assert alerts[0]["company"] == "UPM"

    resolved = resolve_canonical_urls(
        alerts,
        [{"company": "UPM", "title": "Strategy Trainee", "url": "https://upm.wd103.myworkdayjobs.com/job/1", "portal": "workday-upm", "deadline": "2027-02-14"}],
    )
    assert resolved[0]["url"] == "https://upm.wd103.myworkdayjobs.com/job/1"
    assert resolved[0]["deadline"] == "2027-02-14"


def test_mlx_scorer_validation_and_clamping():
    pred = validate_and_normalize_prediction(
        {
            "status": "scored",
            "interest_iem": 120,
            "requirements_match": -5,
            "scores": {"technical": 80, "experience": 60, "behavioral": 90, "career": 95},
            "ghost_risk": "high",
            "ghost_signals": ["reposted 3x"],
        },
        {"key": "upm_strategy", "guard": "clean"},
    )
    assert pred["interest_iem"] == 100
    assert pred["requirements_match"] == 0
    assert pred["overall"] == 81.0
    assert pred["ghost_risk"] == "high"


def test_telegram_digest_dual_meters_wide_open_and_split():
    soon = (date.today() + timedelta(days=2)).isoformat()
    seen = {
        "a": {
            "title": "Strategy Trainee",
            "company": "UPM",
            "url": "https://example.fi/a",
            "location": "Helsinki",
            "first_seen": date.today().isoformat(),
            "deadline": soon,
            "score": 88,
            "interest_iem": 92,
            "requirements_match": 84,
            "flags": ["✓ Clean fit"],
            "ghost_risk": "low",
        },
        "b": {
            "title": "Office Assistant",
            "company": "Epassi",
            "url": "https://example.fi/b",
            "location": "Helsinki",
            "first_seen": date.today().isoformat(),
            "score": 50,  # below 55 overall, but requirements_match >= 75 passes wide-open rule!
            "interest_iem": 45,
            "requirements_match": 90,
            "ghost_risk": "medium",
            "ghost_signals": ["open 50 days"],
        },
    }
    msg = build_message(seen, new_keys={"a", "b"})
    assert "[IEM 92 | Req 84]" in msg
    assert "[IEM 45 | Req 90]" in msg
    assert "⚠ Ghost: medium (open 50 days)" in msg
    assert "Urgent Deadlines" in msg

    long_text = "\n".join(f"• line {i} " + ("x" * 90) for i in range(60))
    chunks = split_telegram_messages(long_text, limit=1000)
    assert len(chunks) > 1
    assert all(len(c) <= 1000 for c in chunks)

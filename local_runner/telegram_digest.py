#!/usr/bin/env python3
"""Format and send the morning job briefing via a private Telegram Bot.

Reads TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID from environment or .env.local.
Supports --dry-run to preview the exact message without sending.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import sys
import urllib.request
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATE = ROOT / "job_scraper" / "seen_jobs.json"
ENV_LOCAL = ROOT / ".env.local"


def load_env_local(path: Path = ENV_LOCAL) -> dict[str, str]:
    env: dict[str, str] = {}
    if not path.is_file():
        return env
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def _days_until(iso_date: str | None, today: date) -> int | None:
    if not iso_date:
        return None
    try:
        return (datetime.strptime(iso_date[:10], "%Y-%m-%d").date() - today).days
    except ValueError:
        return None


def _format_job_line(score: float, job: dict) -> str:
    title = html.escape(job.get("title") or "Untitled")
    company = html.escape(job.get("company") or "Unknown")
    loc = html.escape(job.get("location") or "")
    url = html.escape(job.get("url") or "")
    flags = list(job.get("flags") or [])
    ghost = (job.get("ghost_risk") or "low").lower()
    if ghost in ("medium", "high"):
        gsig = ", ".join((job.get("ghost_signals") or [])[:2])
        flags.append(f"⚠ Ghost: {ghost}" + (f" ({gsig})" if gsig else ""))
    flag_str = f" | {html.escape(' · '.join(flags[:4]))}" if flags else ""
    dl_str = f" | DL {html.escape(job['deadline'])}" if job.get("deadline") else ""
    return (
        f'• {_meter_tag(score, job)} <b>{company}</b> — <a href="{url}">{title}</a>'
        f"{(' (' + loc + ')') if loc else ''}{dl_str}{flag_str}"
    )


def split_telegram_messages(text: str, limit: int = 4000) -> list[str]:
    """Split a long HTML digest cleanly on newline boundaries under Telegram's 4096 limit."""
    if len(text) <= limit:
        return [text]
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for line in text.splitlines():
        add_len = len(line) + (1 if cur else 0)
        if cur and cur_len + add_len > limit:
            chunks.append("\n".join(cur))
            cur = [line]
            cur_len = len(line)
        else:
            cur.append(line)
            cur_len += add_len
    if cur:
        chunks.append("\n".join(cur))
    return chunks


def _meter_tag(score: float, job: dict) -> str:
    iem = job.get("interest_iem")
    req = job.get("requirements_match")
    if iem is None and isinstance(job.get("scores"), dict):
        s = job["scores"]
        if "career" in s and "behavioral" in s:
            iem = round(0.67 * s["career"] + 0.33 * s["behavioral"])
        if "technical" in s and "experience" in s:
            req = round(0.55 * s["technical"] + 0.45 * s["experience"])
    if iem is not None and req is not None:
        return f"[IEM {int(round(iem))} | Req {int(round(req))}]"
    return f"[{int(round(score))}]"


def build_message(
    seen: dict[str, dict],
    new_keys: set[str] | None = None,
    min_score: float = 55.0,
    urgent_days: int = 5,
    health_warnings: list[str] | None = None,
) -> str:
    today = date.today()
    new_hits: list[tuple[float, str, dict]] = []
    urgent_hits: list[tuple[int, float, str, dict]] = []

    for key, job in seen.items():
        if not isinstance(job, dict):
            continue
        status = job.get("status", "new")
        if status in ("expired", "skipped", "applied", "rejected"):
            continue
        if any(job.get(g) == "FAIL" for g in ("location_verdict", "language_verdict", "schedule_verdict")):
            continue
        score = job.get("score")
        if score is None:
            fit_map = {"high": 75.0, "medium": 58.0, "low": 35.0}
            score = fit_map.get(job.get("fit", ""), 50.0)
        score = float(score)
        req_match = job.get("requirements_match")
        passes_threshold = score >= min_score or (req_match is not None and float(req_match) >= 75.0)

        is_new = (new_keys is not None and key in new_keys) or (
            new_keys is None and job.get("first_seen") == today.isoformat()
        )
        if is_new and passes_threshold:
            new_hits.append((score, key, job))

        days_left = _days_until(job.get("deadline"), today)
        if days_left is not None and 0 <= days_left <= urgent_days and passes_threshold:
            urgent_hits.append((days_left, score, key, job))

    new_hits.sort(key=lambda x: x[0], reverse=True)
    urgent_hits.sort(key=lambda x: (x[0], -x[1]))

    lines: list[str] = [f"<b>Morning Job Digest — {today.isoformat()}</b>"]
    if not new_hits and not urgent_hits and not health_warnings:
        lines.append("No new matches (>= 55) or urgent deadlines today.")
        return "\n".join(lines)

    if urgent_hits:
        lines.append("\n<b>Urgent Deadlines (&lt;= 5 days):</b>")
        for days_left, score, _, job in urgent_hits[:8]:
            title = html.escape(job.get("title") or "Untitled")
            company = html.escape(job.get("company") or "Unknown")
            url = html.escape(job.get("url") or "")
            dl = html.escape(job.get("deadline") or "")
            when = "TODAY" if days_left == 0 else f"{days_left}d left"
            lines.append(f'• {_meter_tag(score, job)} <b>{company}</b> — <a href="{url}">{title}</a> ({dl}, {when})')

    if new_hits:
        high = [(s, k, j) for s, k, j in new_hits if s >= 70.0]
        opts = [(s, k, j) for s, k, j in new_hits if s < 70.0]
        if high:
            lines.append(f"\n<b>High Priority ({len(high)}):</b>")
            for score, _, job in high[:12]:
                lines.append(_format_job_line(score, job))
        if opts:
            lines.append(f"\n<b>Options &amp; Stretches ({len(opts)}):</b>")
            for score, _, job in opts[:12]:
                lines.append(_format_job_line(score, job))
        if len(new_hits) > 24:
            lines.append(f"<i>+{len(new_hits) - 24} more in your local HTML dashboard.</i>")

    if health_warnings:
        lines.append("\n<b>Scraper Health Alerts:</b>")
        for w in health_warnings[:6]:
            lines.append(f"• {html.escape(w)}")

    return "\n".join(lines)


def send_telegram(message: str) -> None:
    env = load_env_local()
    token = os.environ.get("TELEGRAM_BOT_TOKEN") or env.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID") or env.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        raise RuntimeError("Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID in .env.local or environment")

    api_url = f"https://api.telegram.org/bot{token}/sendMessage"
    for chunk in split_telegram_messages(message, limit=4000):
        payload = json.dumps(
            {
                "chat_id": chat_id,
                "text": chunk,
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            }
        ).encode("utf-8")
        req = urllib.request.Request(api_url, data=payload, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            if not body.get("ok"):
                raise RuntimeError(f"Telegram API error: {body}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Build and send morning Telegram job digest.")
    ap.add_argument("--state", type=Path, default=STATE)
    ap.add_argument("--min-score", type=float, default=55.0)
    ap.add_argument("--urgent-days", type=int, default=5)
    ap.add_argument("--new-keys", help="Comma-separated list of newly added job keys")
    ap.add_argument("--dry-run", action="store_true", help="Print formatted digest instead of sending")
    args = ap.parse_args()

    doc = json.loads(args.state.read_text(encoding="utf-8"))
    seen = doc.get("seen", doc)
    keys = {k.strip() for k in args.new_keys.split(",") if k.strip()} if args.new_keys else None
    msg = build_message(seen, new_keys=keys, min_score=args.min_score, urgent_days=args.urgent_days)
    if args.dry_run:
        print(msg)
        return 0
    send_telegram(msg)
    print("Telegram digest sent.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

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
import re
import sys
import urllib.request
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATE = ROOT / "job_scraper" / "seen_jobs.json"
ENV_LOCAL = ROOT / ".env.local"

PARTTIME_RE = re.compile(
    r"\b(part[i]?[- ]?time|osa[- ]?aika\w*|tuntityö\w*|working\s+student"
    r"|\d{1,2}\s*[-–]\s*\d{1,2}\s*h\s*/\s*(?:wk|week|vko|viikko))\b",
    re.IGNORECASE,
)
SUMMER_RE = re.compile(
    r"\b(kesätyö\w*|kesäharjoittel\w*|kesäksi|sommarjobb\w*"
    r"|summer\s*(?:202\d|trainee\w*|intern\w*|job\w*|work\w*|role\w*|analyst\w*|associate\w*|employ\w*)"
    r"|summer\b)",
    re.IGNORECASE,
)
TRAINEE_RE = re.compile(r"\b(trainee\w*|intern|internship|harjoittel\w*|oppisopimus\w*|graduate)\b", re.IGNORECASE)

SECTOR_RULES: list[tuple[str, str, str, re.Pattern[str]]] = [
    (
        "consulting",
        "🧭",
        "Consulting & Strategy",
        re.compile(
            r"\b(consult\w*|konsult\w*|advisory|strategy|strategia\w*|mckinsey|bcg|bain|deloitte|pwc|ey|kpmg"
            r"|reddal|august\s+associates|valor\s+partners|korkia|mandatum|solita|reaktor|futurice|netlight"
            r"|columbia\s+road|eficode|siili)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "finance",
        "🏦",
        "Finance & Insurance",
        re.compile(
            r"\b(finance|financial|talous\w*|risk\w*|riskianalyyt\w*|accounting|treasury|revops|audit|banking"
            r"|insurance|vakuutus\w*|investment|m&a|private\s+equity|venture\s+capital|controller"
            r"|nordea|ilmarinen|varma|elo|danske|seb|op\s+ryhmä|lähitapiola)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "startup",
        "🚀",
        "Startup & Tech",
        re.compile(
            r"\b(founder'?s\s+associate|co-?founder|startup|saas|software|product\s+manager|ai\s+engineer"
            r"|ai\s+specialist|data\s+analyst|wicflow|eetify|wolt|oura|smartly|hoxhunt|iceye|iqm|relex"
            r"|supercell|housemarque|inven|verda|epassi)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "industry",
        "🏭",
        "Industry & Operations",
        re.compile(
            r"\b(procurement|hankinta\w*|supply\s+chain|toimitusketju\w*|logistics|logistiikka\w*"
            r"|production|tuotanto\w*|manufacturing|prosessinhoitaja|energy|energia\w*|factory|tehdas\w*"
            r"|operations|upm|stora\s+enso|kone|konecranes|neste|kemira|wärtsilä|wartsila|fortum"
            r"|outokumpu|hiab|vaisala|fingrid|afry|granlund|sitowise|valmet|metsä|abb)\b",
            re.IGNORECASE,
        ),
    ),
]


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


def classify_job_type(job: dict) -> tuple[str, str, str]:
    """Return ``(bucket_key, emoji, badge_label)`` with bucket in ``summer|parttime|other``."""
    head = f"{job.get('title') or ''} {job.get('employment_type') or ''}"
    if PARTTIME_RE.search(head):
        return "parttime", "🕒", "PART-TIME"
    if SUMMER_RE.search(head):
        return "summer", "☀️", "SUMMER JOB"

    body_hint = f"{job.get('description_snippet') or ''} {job.get('body') or ''} {job.get('digest') or ''}"[:800]
    if PARTTIME_RE.search(body_hint) and not SUMMER_RE.search(body_hint):
        return "parttime", "🕒", "PART-TIME"
    if SUMMER_RE.search(body_hint):
        return "summer", "☀️", "SUMMER JOB"

    if TRAINEE_RE.search(head):
        return "other", "🎓", "TRAINEE"
    return "other", "💼", "OTHER"


def classify_sector(job: dict) -> tuple[str, str, str]:
    """Return ``(sector_key, emoji, sector_label)`` for grouping jobs by domain."""
    title_co = f"{job.get('title') or ''} {job.get('company') or ''}"
    for key, emoji, label, pattern in SECTOR_RULES:
        if pattern.search(title_co):
            return key, emoji, label
    body_hint = f"{job.get('digest') or ''} {job.get('description_snippet') or ''}"[:600]
    for key, emoji, label, pattern in SECTOR_RULES:
        if pattern.search(body_hint):
            return key, emoji, label
    return "other", "💼", "Commercial, Sales & Other"


def _meters(score: float, job: dict) -> tuple[int | None, int | None]:
    iem = job.get("interest_iem")
    req = job.get("requirements_match")
    if iem is None and isinstance(job.get("scores"), dict):
        s = job["scores"]
        if "career" in s and "behavioral" in s:
            iem = round(0.67 * s["career"] + 0.33 * s["behavioral"])
        if "technical" in s and "experience" in s:
            req = round(0.55 * s["technical"] + 0.45 * s["experience"])
    return (
        int(round(iem)) if iem is not None else None,
        int(round(req)) if req is not None else None,
    )


def _overall_pill(score: float) -> str:
    dot = "🟣" if score >= 75 else ("🔵" if score >= 60 else "⚪")
    return f"{dot} <b>Overall {int(round(score))}</b>"


def _meter_pill(label: str, val: int) -> str:
    dot = "🟢" if val >= 75 else ("🟡" if val >= 55 else "🟠")
    return f"{dot} <b>{label} {val}</b>"


def _ghost_pill(job: dict) -> str:
    ghost = (job.get("ghost_risk") or "low").lower()
    if ghost == "high":
        sig = ", ".join((job.get("ghost_signals") or [])[:2])
        return f"🔴 <b>Ghost: HIGH</b>" + (f" <i>({html.escape(sig)})</i>" if sig else "")
    if ghost == "medium":
        sig = ", ".join((job.get("ghost_signals") or [])[:2])
        return f"🟠 <b>Ghost: med</b>" + (f" <i>({html.escape(sig)})</i>" if sig else "")
    return "🟢 <b>Real</b>"


def _deadline_pill(deadline: str | None, today: date) -> str:
    if not deadline:
        return ""
    dl = html.escape(deadline)
    days_left = _days_until(deadline, today)
    if days_left is not None and days_left <= 3:
        when = "TODAY" if days_left == 0 else f"{days_left}d"
        return f" · 🔴 <b>DL {dl} ({when})</b>"
    if days_left is not None and days_left <= 7:
        return f" · 🟠 <b>DL {dl} ({days_left}d)</b>"
    return f" · 🔵 <b>DL {dl}</b>"


def _format_job_card(score: float, job: dict, today: date) -> str:
    _, emoji, badge = classify_job_type(job)
    title = html.escape(job.get("title") or "Untitled")
    company = html.escape(job.get("company") or "Unknown")
    loc = html.escape(job.get("location") or "")
    url = html.escape(job.get("url") or "")

    line1 = f'{emoji} <b>{badge}</b> · <b>{company}</b> — <a href="{url}">{title}</a>'
    if loc:
        line1 += f" ({loc})"

    iem, req = _meters(score, job)
    pills = [_overall_pill(score)]
    if iem is not None:
        pills.append(_meter_pill("IEM", iem))
    if req is not None:
        pills.append(_meter_pill("Match", req))
    pills.append(_ghost_pill(job))
    line2 = " · ".join(pills) + _deadline_pill(job.get("deadline"), today)

    card_lines = [line1, line2]

    digest = " ".join(str(job.get("digest") or "").split())
    if digest:
        if len(digest) > 160:
            digest = digest[:157].rstrip() + "..."
        card_lines.append(f"↳ <i>{html.escape(digest)}</i>")

    raw_flags = [str(f).strip() for f in (job.get("flags") or []) if str(f).strip()]
    watch_flags = [
        f.lstrip("⚠ ").strip()
        for f in raw_flags
        if "clean fit" not in f.lower() and "ghost" not in f.lower()
    ][:3]
    gaps = [str(g).strip() for g in (job.get("gaps") or []) if str(g).strip()]

    if watch_flags:
        card_lines.append(f"⚠️ {html.escape(' · '.join(watch_flags))}")
    elif gaps:
        card_lines.append(f"⚠️ {html.escape(gaps[0])}")

    return "\n".join(card_lines)


def split_telegram_messages(text: str, limit: int = 4000) -> list[str]:
    """Split a long HTML digest cleanly on card/paragraph boundaries under Telegram's 4096 limit."""
    if len(text) <= limit:
        return [text]
    blocks = text.split("\n\n")
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for block in blocks:
        if len(block) > limit:
            if cur:
                chunks.append("\n\n".join(cur))
                cur = []
                cur_len = 0
            line_cur: list[str] = []
            line_len = 0
            for line in block.splitlines():
                add = len(line) + (1 if line_cur else 0)
                if line_cur and line_len + add > limit:
                    chunks.append("\n".join(line_cur))
                    line_cur = [line]
                    line_len = len(line)
                else:
                    line_cur.append(line)
                    line_len += add
            if line_cur:
                chunks.append("\n".join(line_cur))
            continue

        add_len = len(block) + (2 if cur else 0)
        if cur and cur_len + add_len > limit:
            chunks.append("\n\n".join(cur))
            cur = [block]
            cur_len = len(block)
        else:
            cur.append(block)
            cur_len += add_len
    if cur:
        chunks.append("\n\n".join(cur))
    return chunks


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
            score = job.get("overall")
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

    sched_counts = {"summer": 0, "parttime": 0, "other": 0}
    grouped: dict[str, tuple[str, str, list[tuple[float, str, dict]]]] = {}
    for score, key, job in new_hits[:24]:
        bucket, _, _ = classify_job_type(job)
        sched_counts[bucket] += 1
        skey, semoji, slabel = classify_sector(job)
        if skey not in grouped:
            grouped[skey] = (semoji, slabel, [])
        grouped[skey][2].append((score, key, job))

    # Count remaining hits (>24) in schedule mix too
    for _, _, job in new_hits[24:]:
        bucket, _, _ = classify_job_type(job)
        sched_counts[bucket] += 1

    header = [f"<b>📬 Morning Job Digest — {today.isoformat()}</b>"]
    if not new_hits and not urgent_hits and not health_warnings:
        header.append("No new matches (&gt;= 55) or urgent deadlines today.")
        return "\n".join(header)

    if new_hits:
        header.append(
            f"<b>Schedule Mix:</b> ☀️ <b>{sched_counts['summer']} Summer</b> · "
            f"🕒 <b>{sched_counts['parttime']} Part-Time</b> · "
            f"🎓 <b>{sched_counts['other']} Trainee/Other</b>"
        )
        ordered_sectors = sorted(
            grouped.items(),
            key=lambda kv: (-max(x[0] for x in kv[1][2]), -len(kv[1][2])),
        )
        sec_summary = " · ".join(
            f"{semoji} <b>{len(items)} {slabel.split(' & ')[0].split(',')[0]}</b>"
            for _, (semoji, slabel, items) in ordered_sectors
        )
        header.append(f"<b>Sectors:</b> {sec_summary}")

    sections: list[str] = ["\n".join(header)]

    if urgent_hits:
        u_lines = ["<b>⏰ Urgent Deadlines (&lt;= 5 days):</b>"]
        for days_left, score, _, job in urgent_hits[:8]:
            _, emoji, badge = classify_job_type(job)
            title = html.escape(job.get("title") or "Untitled")
            company = html.escape(job.get("company") or "Unknown")
            url = html.escape(job.get("url") or "")
            dl = html.escape(job.get("deadline") or "")
            when = "TODAY" if days_left == 0 else f"{days_left}d left"
            iem, req = _meters(score, job)
            stat = (
                f"{_overall_pill(score)} · {_meter_pill('IEM', iem)} · {_meter_pill('Match', req)}"
                if iem is not None and req is not None
                else _overall_pill(score)
            )
            u_lines.append(
                f'{emoji} <b>{badge}</b> · {stat} · <b>{company}</b> — <a href="{url}">{title}</a> '
                f'(🔴 <b>{dl}, {when}</b>)'
            )
        sections.append("\n".join(u_lines))

    if new_hits:
        ordered_sectors = sorted(
            grouped.items(),
            key=lambda kv: (-max(x[0] for x in kv[1][2]), -len(kv[1][2])),
        )
        for _, (semoji, slabel, items) in ordered_sectors:
            sections.append(f"<b>{semoji} {html.escape(slabel)} ({len(items)})</b>")
            for score, _, job in items:
                sections.append(_format_job_card(score, job, today))
        if len(new_hits) > 24:
            sections.append(f"<i>+{len(new_hits) - 24} more in your local HTML dashboard.</i>")

    if health_warnings:
        h_lines = ["<b>⚠️ Scraper Health Alerts:</b>"]
        for w in health_warnings[:6]:
            h_lines.append(f"• {html.escape(w)}")
        sections.append("\n".join(h_lines))

    return "\n\n".join(sections)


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

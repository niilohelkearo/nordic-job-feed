#!/usr/bin/env python3
"""Parse official LinkedIn Job Alert emails into scrape_state.py JSON candidates.

Supports:
  1. --imap  : Read-only IMAP fetch from Gmail (reads GMAIL_ADDRESS & GMAIL_APP_PASSWORD from .env.local)
  2. --eml   : Parse a saved .eml file locally
  3. --text  : Parse plain text / HTML copied from an email or Goldfish snapshot

Zero LinkedIn scraping or login-wall bypassing: reads only emails sent directly to your inbox.
"""

from __future__ import annotations

import argparse
import email
import imaplib
import json
import os
import re
import sys
from datetime import date, timedelta
from email.message import Message
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

ROOT = Path(__file__).resolve().parent.parent
ENV_LOCAL = ROOT / ".env.local"

LINKEDIN_JOB_ID_RE = re.compile(r"linkedin\.com/(?:comm/)?jobs/view/(\d+)", re.IGNORECASE)
LINKEDIN_TRACK_RE = re.compile(r"https?://[^\s\"'<>]*linkedin\.com/[^\s\"'<>]+", re.IGNORECASE)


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


def _clean_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _canonical_job_url(raw_url: str) -> str | None:
    raw_url = unquote(raw_url.replace("&amp;", "&"))
    m = LINKEDIN_JOB_ID_RE.search(raw_url)
    if m:
        return f"https://www.linkedin.com/jobs/view/{m.group(1)}/"
    parsed = urlsplit(raw_url)
    qs = parse_qs(parsed.query)
    for key in ("url", "redirect", "target"):
        if key in qs:
            m2 = LINKEDIN_JOB_ID_RE.search(unquote(qs[key][0]))
            if m2:
                return f"https://www.linkedin.com/jobs/view/{m2.group(1)}/"
    return None


def parse_alert_text(html_or_text: str, received_date: str | None = None) -> list[dict]:
    """Extract canonical LinkedIn job listings from alert email HTML or plain text."""
    jobs: list[dict] = []
    seen_ids: set[str] = set()
    today = received_date or date.today().isoformat()

    # Try structured anchor parsing first if HTML tags are present
    if "<a " in html_or_text.lower():
        anchor_re = re.compile(
            r'<a[^>]+href=["\']([^"\']+linkedin\.com/[^"\']+)["\'][^>]*>(.*?)</a>',
            re.IGNORECASE | re.DOTALL,
        )
        for m in anchor_re.finditer(html_or_text):
            canon = _canonical_job_url(m.group(1))
            if not canon or canon in seen_ids:
                continue
            label = _clean_ws(re.sub(r"<[^>]+>", " ", m.group(2)))
            if not label or len(label) < 3 or label.lower() in ("view job", "apply", "apply now", "see all jobs"):
                continue
            # Peek right after anchor for Company · Location
            tail = html_or_text[m.end() : m.end() + 500]
            tail_text = _clean_ws(re.sub(r"<[^>]+>", " | ", tail))
            parts = [p.strip() for p in tail_text.split("|") if p.strip() and len(p.strip()) > 1]
            company = parts[0] if parts and parts[0].lower() != label.lower() else None
            location = parts[1] if len(parts) > 1 else "Finland"
            seen_ids.add(canon)
            jobs.append(
                {
                    "title": label,
                    "company": company,
                    "url": canon,
                    "location": location,
                    "first_seen": today,
                    "posted_date": today,
                    "deadline": None,
                    "employment_type": None,
                    "fit": "medium",
                    "status": "new",
                    "portal": "linkedin-alert",
                    "source": "cli",
                }
            )

    # Fallback: plain-text URL extraction
    if not jobs:
        lines = [ln.strip() for ln in html_or_text.splitlines() if ln.strip()]
        for i, line in enumerate(lines):
            for u in LINKEDIN_TRACK_RE.findall(line):
                canon = _canonical_job_url(u)
                if not canon or canon in seen_ids:
                    continue
                title = lines[i - 2] if i >= 2 else (lines[i - 1] if i >= 1 else "LinkedIn Job")
                company = lines[i - 1] if i >= 2 else None
                seen_ids.add(canon)
                jobs.append(
                    {
                        "title": _clean_ws(title)[:140],
                        "company": _clean_ws(company)[:80] if company else None,
                        "url": canon,
                        "location": "Finland",
                        "first_seen": today,
                        "posted_date": today,
                        "deadline": None,
                        "employment_type": None,
                        "fit": "medium",
                        "status": "new",
                        "portal": "linkedin-alert",
                        "source": "cli",
                    }
                )
    return jobs


def _extract_message_body(msg: Message) -> str:
    html_parts: list[str] = []
    text_parts: list[str] = []
    if msg.is_multipart():
        for part in msg.walk():
            ctype = part.get_content_type()
            payload = part.get_payload(decode=True)
            if not payload:
                continue
            charset = part.get_content_charset() or "utf-8"
            decoded = payload.decode(charset, errors="ignore")
            if ctype == "text/html":
                html_parts.append(decoded)
            elif ctype == "text/plain":
                text_parts.append(decoded)
    else:
        payload = msg.get_payload(decode=True)
        if payload:
            decoded = payload.decode(msg.get_content_charset() or "utf-8", errors="ignore")
            if msg.get_content_type() == "text/html":
                html_parts.append(decoded)
            else:
                text_parts.append(decoded)
    return "\n".join(html_parts) if html_parts else "\n".join(text_parts)


def resolve_canonical_urls(alerts: list[dict], feed_jobs: list[dict]) -> list[dict]:
    """Upgrade LinkedIn alert URLs to direct employer ATS/board URLs when (company, title) matches."""
    index: dict[tuple[str, str], dict] = {}
    for fj in feed_jobs:
        comp = _clean_ws(fj.get("company") or "").lower()
        title = _clean_ws(fj.get("title") or "").lower()
        if comp and title and "linkedin.com" not in (fj.get("url") or ""):
            index[(comp, title)] = fj

    resolved: list[dict] = []
    for a in alerts:
        comp = _clean_ws(a.get("company") or "").lower()
        title = _clean_ws(a.get("title") or "").lower()
        match = index.get((comp, title))
        if match:
            resolved.append(
                {
                    **a,
                    "url": match["url"],
                    "portal": match.get("portal") or a.get("portal"),
                    "deadline": match.get("deadline") or a.get("deadline"),
                    "location": match.get("location") or a.get("location"),
                }
            )
        else:
            resolved.append(a)
    return resolved


def fetch_imap_alerts(days: int = 2) -> list[dict]:
    env = load_env_local()
    user = os.environ.get("GMAIL_ADDRESS") or env.get("GMAIL_ADDRESS")
    pw = os.environ.get("GMAIL_APP_PASSWORD") or env.get("GMAIL_APP_PASSWORD")
    host = os.environ.get("IMAP_HOST") or env.get("IMAP_HOST") or "imap.gmail.com"
    if not user or not pw:
        print(
            "linkedin_alerts: GMAIL_ADDRESS / GMAIL_APP_PASSWORD not set in .env.local; skipping IMAP.",
            file=sys.stderr,
        )
        return []

    since_str = (date.today() - timedelta(days=days)).strftime("%d-%b-%Y")
    all_jobs: list[dict] = []
    seen_urls: set[str] = set()
    with imaplib.IMAP4_SSL(host) as mail:
        mail.login(user, pw)
        mail.select("INBOX", readonly=True)
        status, data = mail.search(None, f'(FROM "jobalerts-noreply@linkedin.com" SINCE "{since_str}")')
        if status != "OK" or not data or not data[0]:
            return []
        for msg_id in data[0].split():
            st, msg_data = mail.fetch(msg_id, "(RFC822)")
            if st != "OK" or not msg_data or not isinstance(msg_data[0], tuple):
                continue
            msg = email.message_from_bytes(msg_data[0][1])
            body = _extract_message_body(msg)
            for job in parse_alert_text(body):
                if job["url"] not in seen_urls:
                    seen_urls.add(job["url"])
                    all_jobs.append(job)
    return all_jobs


def main() -> int:
    ap = argparse.ArgumentParser(description="Extract jobs from official LinkedIn Job Alert emails.")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--imap", action="store_true", help="Fetch recent alerts via read-only IMAP")
    group.add_argument("--eml", type=Path, help="Parse a local .eml file")
    group.add_argument("--text", type=Path, help="Parse a local HTML or plain-text file")
    ap.add_argument("--days", type=int, default=2, help="IMAP lookback days (default: 2)")
    ap.add_argument("--out", type=Path, help="Optional JSON output file")
    args = ap.parse_args()

    if args.imap:
        jobs = fetch_imap_alerts(days=args.days)
    elif args.eml:
        msg = email.message_from_bytes(args.eml.read_bytes())
        jobs = parse_alert_text(_extract_message_body(msg))
    else:
        jobs = parse_alert_text(args.text.read_text(encoding="utf-8"))

    out_str = json.dumps(jobs, indent=2, ensure_ascii=False) + "\n"
    if args.out:
        args.out.write_text(out_str, encoding="utf-8")
        print(json.dumps({"count": len(jobs), "out": str(args.out)}))
    else:
        print(out_str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

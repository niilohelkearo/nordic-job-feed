#!/usr/bin/env python3
"""Deterministic pre-filter for overnight job feeds (0 LLM tokens).

Drops obvious senior/executive titles and pure-Swedish postings while keeping
all student, trainee, intern, kesätyö, junior, analyst, associate, and
part-time postings so the wide-net rubric can score and flag them properly.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

EARLY_CAREER_RESCUE_RE = re.compile(
    r"\b(intern|internship|trainee|kesätyö|kesäharjoittel|harjoittelij|junior|"
    r"student|opiskelij|graduate|entry[\s-]?level|founder'?s?\s+associate|"
    r"part[\s-]?time|osa[\s-]?aikain|assistant)\b",
    re.IGNORECASE,
)

SENIOR_TITLE_RE = re.compile(
    r"\b(senior|sr\.?|staff|principal|lead\b|director|vp|vice\s+president|"
    r"head\s+of|chief|cfo|cto|coo|ceo|partner|architect|distinguished|"
    r"senior\s+manager|team\s+lead|engineering\s+manager|group\s+manager|"
    r"esihenkilö|johtaja|päällikkö|vanhempi\s+asiantuntija|johtava)\b",
    re.IGNORECASE,
)

SWEDISH_TITLE_RE = re.compile(
    r"\b(söker|svenska|tjänst|anställning|företag|erfarenhet|sommarjobb|"
    r"revision,\s*mariehamn|åland|mariehamn|redovisningsekonom|ekonomiassistent|"
    r"affärsutvecklare|projektledare|kundservice)\b",
    re.IGNORECASE,
)

SWEDISH_REQUIRED_BODY_RE = re.compile(
    r"(fluent\s+(in\s+)?swedish|sujuva\s+ruotsi|ruotsin\s+kielen\s+(sujuva|erinomainen)|"
    r"flytande\s+svenska|svenska\s+och\s+engelska\s+är\s+ett\s+krav|"
    r"edellytämme\s+[^.\n]{0,40}ruotsi)",
    re.IGNORECASE,
)

NON_IEM_CAD_RE = re.compile(
    r"\b(sähkösuunnittel|lvi[\s-]?suunnittel|rakennesuunnittel|sprinklerisuunnittel|"
    r"sähköasemasuunnittel|talotekniikkasuunnittel|arkkitehtisuunnittel)\b",
    re.IGNORECASE,
)

HARD_YEARS_RE = re.compile(
    r"\b(6|7|8|9|10)\+?\s*(years?|vuoden|vuotta)\s+(of\s+)?(experience|työkokemust)",
    re.IGNORECASE,
)


def evaluate_prefilter(job: dict, body_text: str | None = None) -> tuple[bool, str | None]:
    """Return (keep, skip_reason)."""
    title = (job.get("title") or "").strip()
    location = (job.get("location") or "").strip()
    snippet = (job.get("description_snippet") or "").strip()
    combined_meta = f"{title} {location} {snippet}"

    if SWEDISH_TITLE_RE.search(combined_meta):
        return False, "language_gate:swedish_posting"
    if body_text and SWEDISH_REQUIRED_BODY_RE.search(body_text):
        return False, "language_gate:swedish_required"

    if NON_IEM_CAD_RE.search(title):
        return False, "domain_gate:specialized_building_cad"

    is_early_career = bool(EARLY_CAREER_RESCUE_RE.search(title))
    if not is_early_career and SENIOR_TITLE_RE.search(title):
        return False, "seniority_gate:senior_or_exec_title"

    if not is_early_career and body_text and HARD_YEARS_RE.search(body_text):
        return False, "seniority_gate:6plus_years_required"

    return True, None


def filter_jobs(jobs: list[dict], bodies: dict[str, str] | None = None) -> tuple[list[dict], list[dict]]:
    kept: list[dict] = []
    dropped: list[dict] = []
    bodies = bodies or {}
    for job in jobs:
        key = job.get("key") or job.get("url") or ""
        keep, reason = evaluate_prefilter(job, bodies.get(key))
        if keep:
            kept.append(job)
        else:
            dropped.append({**job, "prefilter_reason": reason})
    return kept, dropped


def main() -> int:
    ap = argparse.ArgumentParser(description="Deterministic 0-token pre-filter for job listings.")
    ap.add_argument("--in", dest="inp", type=Path, required=True, help="Input JSON array or {results: [...]}")
    ap.add_argument("--out", type=Path, help="Write kept JSON array here")
    args = ap.parse_args()

    raw = json.loads(args.inp.read_text(encoding="utf-8"))
    jobs = raw["results"] if isinstance(raw, dict) and "results" in raw else raw
    kept, dropped = filter_jobs(jobs)
    summary = {"total": len(jobs), "kept": len(kept), "dropped": len(dropped)}
    if args.out:
        args.out.write_text(json.dumps(kept, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(summary))
    else:
        print(json.dumps({**summary, "results": kept}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

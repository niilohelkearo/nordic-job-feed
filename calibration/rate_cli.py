#!/usr/bin/env python3
"""Interactive terminal rating tool for Phase 2.5 personal calibration.

Presents one job posting at a time, collects dual-meter ratings:
  - Meter 1: interest_iem (1-5 -> 20/40/60/80/95)
  - Meter 2: requirements_match (1-5 -> 20/40/60/80/95)
  - Quick label (Dream / Strong / Stretch / Skip) + 1-line "Why?"
Saves incrementally after every rating to calibration_gold.json (CONTRACT.md §4).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SCALE_MAP = {1: 20, 2: 40, 3: 60, 4: 80, 5: 95}
LABEL_ANCHORS = {"Dream": 90, "Strong": 78, "Stretch": 62, "Skip": 25}
LABEL_SHORTCUTS = {"d": "Dream", "s": "Strong", "t": "Stretch", "k": "Skip"}


def derive_label(interest_iem: int, requirements_match: int) -> str:
    avg = (interest_iem + requirements_match) / 2.0
    if interest_iem >= 80 and requirements_match >= 80:
        return "Dream"
    if avg >= 70 or (requirements_match >= 80 and interest_iem >= 40):
        return "Strong"
    if avg >= 50 or requirements_match >= 60 or interest_iem >= 60:
        return "Stretch"
    return "Skip"


def export_boundary_examples(gold_jobs: list[dict], per_bucket: int = 3) -> str:
    """Format sharpest calibrated examples into a Markdown table for compact_rubric.md."""
    buckets: dict[str, list[dict]] = {"Dream": [], "Strong": [], "Stretch": [], "Skip": []}
    for job in gold_jobs:
        rating = job.get("user_rating")
        if rating in buckets:
            buckets[rating].append(job)

    lines = [
        "## Calibrated Boundary Examples",
        "",
        "| Rating | IEM | Req | Company — Title | Why |",
        "|---|---:|---:|---|---|",
    ]
    for label in ("Dream", "Strong", "Stretch", "Skip"):
        for job in buckets[label][:per_bucket]:
            iem = job.get("user_interest_iem", "-")
            req = job.get("user_requirements_match", "-")
            comp = (job.get("company") or "Unknown").replace("|", "/")
            title = (job.get("title") or "Untitled").replace("|", "/")
            why = (job.get("user_reason") or "").replace("|", "/")
            lines.append(f"| {label} | {iem} | {req} | {comp} — {title} | {why} |")
    return "\n".join(lines) + "\n"


def _prompt_scale(prompt_text: str) -> int | None:
    while True:
        raw = input(prompt_text).strip().lower()
        if raw in ("q", "quit"):
            return None
        if raw in ("1", "2", "3", "4", "5"):
            return SCALE_MAP[int(raw)]
        print("Enter 1-5 (or 'q' to save & quit).")


def run_interactive(pool_path: Path, out_path: Path) -> int:
    raw = json.loads(pool_path.read_text(encoding="utf-8"))
    pool_jobs = raw.get("jobs") if isinstance(raw, dict) and "jobs" in raw else raw.get("results", raw)

    existing: dict[str, dict] = {}
    if out_path.is_file():
        old = json.loads(out_path.read_text(encoding="utf-8"))
        for j in old.get("jobs", []):
            existing[j["url"]] = j

    gold_list: list[dict] = list(existing.values())
    total = len(pool_jobs)
    for idx, job in enumerate(pool_jobs, start=1):
        url = job["url"]
        if url in existing and existing[url].get("user_rating"):
            continue
        print(f"\n[{idx}/{total}] {job.get('company') or 'Unknown'} — {job['title']}")
        print(f"Location: {job.get('location') or 'N/A'} | Portal: {job.get('portal') or 'N/A'}")
        print(f"URL: {url}")
        snippet = job.get("body_clean") or job.get("snippet") or job.get("description_snippet") or ""
        if snippet:
            print(f"Preview: {snippet[:400]}")

        action = input("Press [Enter] to rate, [s] to skip for now, [q] to quit: ").strip().lower()
        if action == "q":
            break
        if action == "s":
            continue

        iem = _prompt_scale("Meter 1 — Interest / IEM relevance (1=None .. 5=Dream): ")
        if iem is None:
            break
        req = _prompt_scale("Meter 2 — Requirements match (1=Unlikely .. 5=Clean fit): ")
        if req is None:
            break

        suggested = derive_label(iem, req)
        lbl_raw = input(f"Label [d=Dream, s=Strong, t=Stretch, k=Skip | Enter={suggested}]: ").strip().lower()
        label = LABEL_SHORTCUTS.get(lbl_raw, suggested)
        reason = input("Why (1 line)? ").strip()

        record = {
            "id": job.get("id") or (len(gold_list) + 1),
            "title": job["title"],
            "company": job.get("company"),
            "location": job.get("location"),
            "portal": job.get("portal"),
            "url": url,
            "body_clean": snippet[:4000],
            "user_rating": label,
            "user_interest_iem": iem,
            "user_requirements_match": req,
            "user_score_anchor": LABEL_ANCHORS[label],
            "user_reason": reason,
        }
        existing[url] = record
        gold_list = list(existing.values())
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"jobs": gold_list}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Saved ({len(gold_list)} total calibrated).")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Interactive Phase 2.5 job rating & boundary exporter.")
    ap.add_argument("--pool", type=Path, help="Input pool JSON (calibration_pool.json or latest_jobs.json)")
    ap.add_argument("--out", type=Path, default=Path("calibration_gold.json"))
    ap.add_argument("--export-boundary-examples", action="store_true")
    ap.add_argument("--in", dest="inp", type=Path, help="Existing calibration_gold.json for --export-boundary-examples")
    args = ap.parse_args()

    if args.export_boundary_examples:
        src = args.inp or args.out
        data = json.loads(src.read_text(encoding="utf-8"))
        print(export_boundary_examples(data.get("jobs", [])))
        return 0

    if not args.pool:
        ap.error("--pool is required unless --export-boundary-examples is set")
    return run_interactive(args.pool, args.out)


if __name__ == "__main__":
    raise SystemExit(main())

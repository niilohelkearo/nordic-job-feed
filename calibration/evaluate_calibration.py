#!/usr/bin/env python3
"""Measure local MLX model precision against the user's Gold Calibration Set."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

WEIGHTS = {"technical": 0.30, "experience": 0.25, "behavioral": 0.15, "career": 0.30}


def overall_score(pred: dict) -> float:
    scores = pred.get("scores") or {}
    if all(k in scores for k in WEIGHTS):
        return sum(float(scores[k]) * w for k, w in WEIGHTS.items())
    iem = pred.get("interest_iem")
    req = pred.get("requirements_match")
    if iem is not None and req is not None:
        return 0.45 * float(iem) + 0.55 * float(req)
    return float(pred.get("overall", 0.0))


def _average_ranks(values: list[float]) -> list[float]:
    n = len(values)
    indexed = sorted(enumerate(values), key=lambda x: x[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and indexed[j][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        i = j
    return ranks


def spearman_rho(xs: list[float], ys: list[float]) -> float:
    """Compute Spearman rank correlation in pure Python with average tie-breaking."""
    if len(xs) != len(ys) or len(xs) < 2:
        return 0.0
    rx = _average_ranks(xs)
    ry = _average_ranks(ys)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den_x = math.sqrt(sum((a - mx) ** 2 for a in rx))
    den_y = math.sqrt(sum((b - my) ** 2 for b in ry))
    if den_x == 0.0 or den_y == 0.0:
        return 0.0
    return num / (den_x * den_y)


def passes_telegram_gate(pred: dict, min_score: float = 55.0) -> bool:
    if any(pred.get(g) == "FAIL" for g in ("location_verdict", "language_verdict", "schedule_verdict")):
        return False
    ov = overall_score(pred)
    req = pred.get("requirements_match")
    return ov >= min_score or (req is not None and float(req) >= 75.0)


def evaluate(gold_jobs: list[dict], predictions: list[dict]) -> dict:
    pred_by_key = {}
    for p in predictions:
        if "key" in p:
            pred_by_key[str(p["key"])] = p
        if "url" in p:
            pred_by_key[str(p["url"])] = p

    paired: list[tuple[dict, dict]] = []
    for g in gold_jobs:
        p = pred_by_key.get(str(g.get("url"))) or pred_by_key.get(str(g.get("id"))) or pred_by_key.get(str(g.get("key")))
        if p is not None and g.get("user_score_anchor") is not None:
            paired.append((g, p))

    if not paired:
        raise ValueError("No matching predictions found for Gold Set entries.")

    true_overall = [float(g["user_score_anchor"]) for g, _ in paired]
    pred_overall = [overall_score(p) for _, p in paired]
    overall_mae = sum(abs(a - b) for a, b in zip(true_overall, pred_overall)) / len(paired)
    overall_rho = spearman_rho(true_overall, pred_overall)

    iem_pairs = [(float(g["user_interest_iem"]), float(p["interest_iem"])) for g, p in paired if g.get("user_interest_iem") is not None and p.get("interest_iem") is not None]
    req_pairs = [(float(g["user_requirements_match"]), float(p["requirements_match"])) for g, p in paired if g.get("user_requirements_match") is not None and p.get("requirements_match") is not None]

    iem_mae = sum(abs(a - b) for a, b in iem_pairs) / len(iem_pairs) if iem_pairs else None
    iem_rho = spearman_rho([a for a, _ in iem_pairs], [b for _, b in iem_pairs]) if len(iem_pairs) >= 2 else None
    req_mae = sum(abs(a - b) for a, b in req_pairs) / len(req_pairs) if req_pairs else None
    req_rho = spearman_rho([a for a, _ in req_pairs], [b for _, b in req_pairs]) if len(req_pairs) >= 2 else None

    pos_jobs = [(g, p) for g, p in paired if g.get("user_rating") in ("Dream", "Strong")]
    missed_pos = [
        {"title": g["title"], "company": g.get("company"), "pred_overall": round(overall_score(p), 1), "user_reason": g.get("user_reason")}
        for g, p in pos_jobs
        if not passes_telegram_gate(p)
    ]
    fnr = len(missed_pos) / len(pos_jobs) if pos_jobs else 0.0

    pinged = [(g, p) for g, p in paired if passes_telegram_gate(p)]
    good_pings = sum(1 for g, _ in pinged if g.get("user_rating") in ("Dream", "Strong", "Stretch"))
    tg_precision = good_pings / len(pinged) if pinged else 1.0

    disagreements = sorted(
        [
            {
                "title": g["title"],
                "company": g.get("company"),
                "user_rating": g.get("user_rating"),
                "user_score": g.get("user_score_anchor"),
                "pred_overall": round(overall_score(p), 1),
                "abs_err": round(abs(float(g["user_score_anchor"]) - overall_score(p)), 1),
                "user_reason": g.get("user_reason"),
            }
            for g, p in paired
        ],
        key=lambda x: x["abs_err"],
        reverse=True,
    )[:5]

    return {
        "evaluated": len(paired),
        "overall_mae": round(overall_mae, 2),
        "overall_spearman_rho": round(overall_rho, 3),
        "interest_iem_mae": round(iem_mae, 2) if iem_mae is not None else None,
        "interest_iem_rho": round(iem_rho, 3) if iem_rho is not None else None,
        "requirements_match_mae": round(req_mae, 2) if req_mae is not None else None,
        "requirements_match_rho": round(req_rho, 3) if req_rho is not None else None,
        "dream_strong_fnr": round(fnr, 3),
        "missed_dream_strong": missed_pos,
        "telegram_precision": round(tg_precision, 3),
        "top_disagreements": disagreements,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate model predictions against Gold Calibration Set.")
    ap.add_argument("--gold", type=Path, required=True, help="Path to calibration_gold.json")
    ap.add_argument("--preds", type=Path, required=True, help="Path to predictions JSON array")
    args = ap.parse_args()

    gold_doc = json.loads(args.gold.read_text(encoding="utf-8"))
    preds = json.loads(args.preds.read_text(encoding="utf-8"))
    report = evaluate(gold_doc.get("jobs", []), preds)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Prepare private chat-JSONL from calibration_gold.json and train an M4 MLX LoRA adapter."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

SYSTEM_PROMPT = (
    "You are a strict, rubric-conditioned Nordic job-fit evaluator. "
    "Return ONLY valid JSON with status, interest_iem, requirements_match, "
    "scores, location_verdict, language_verdict, schedule_verdict, ghost_risk, "
    "ghost_signals, deadline, flags, strengths, gaps, and digest."
)


def _approx_subscores(iem: int, req: int) -> dict[str, int]:
    return {
        "technical": max(0, min(100, req)),
        "experience": max(0, min(100, req)),
        "behavioral": max(0, min(100, iem)),
        "career": max(0, min(100, iem)),
    }


def build_chat_examples(gold_jobs: list[dict], rubric_text: str) -> list[dict]:
    examples: list[dict] = []
    for job in gold_jobs:
        if not job.get("user_rating"):
            continue
        anchor = int(job.get("user_score_anchor") or 60)
        iem = int(job.get("user_interest_iem") or anchor)
        req = int(job.get("user_requirements_match") or anchor)
        target = {
            "status": "scored",
            "interest_iem": iem,
            "requirements_match": req,
            "scores": _approx_subscores(iem, req),
            "location_verdict": "PASS",
            "language_verdict": "PASS",
            "schedule_verdict": "FAIL" if job["user_rating"] == "Skip" and "full-time" in (job.get("user_reason") or "").lower() else "PASS",
            "ghost_risk": "low",
            "ghost_signals": [],
            "deadline": None,
            "flags": ["✓ Clean fit"] if job["user_rating"] in ("Dream", "Strong") else [],
            "strengths": [job["user_reason"]] if job.get("user_reason") and job["user_rating"] != "Skip" else [],
            "gaps": [job["user_reason"]] if job.get("user_reason") and job["user_rating"] in ("Stretch", "Skip") else [],
            "digest": f"{job['title']} at {job.get('company') or 'Unknown'} ({job.get('location') or 'Finland'}).",
        }
        user_msg = (
            f"## Candidate Rubric\n{rubric_text}\n\n"
            f"## Job Posting\n"
            f"Title: {job['title']}\n"
            f"Company: {job.get('company')}\n"
            f"Location: {job.get('location')}\n"
            f"Body:\n{(job.get('body_clean') or job.get('snippet') or '')[:3000]}\n"
        )
        examples.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)},
                ]
            }
        )
    return examples


def write_mlx_dataset(examples: list[dict], work_dir: Path) -> tuple[int, int]:
    work_dir.mkdir(parents=True, exist_ok=True)
    split_idx = max(1, int(len(examples) * 0.85))
    train_rows = examples[:split_idx]
    valid_rows = examples[split_idx:] or examples[-1:]

    (work_dir / "train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8"
    )
    (work_dir / "valid.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in valid_rows) + "\n", encoding="utf-8"
    )
    return len(train_rows), len(valid_rows)


def build_lora_command(model: str, work_dir: Path, adapter_path: Path, iters: int = 100) -> list[str]:
    return [
        sys.executable,
        "-m",
        "mlx_lm.lora",
        "--model",
        model,
        "--train",
        "--data",
        str(work_dir),
        "--batch-size",
        "1",
        "--num-layers",
        "8",
        "--iters",
        str(iters),
        "--learning-rate",
        "1e-5",
        "--adapter-path",
        str(adapter_path),
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description="Train a private Apple M4 MLX LoRA adapter from calibration_gold.json.")
    ap.add_argument("--gold", type=Path, required=True)
    ap.add_argument("--rubric", type=Path, required=True)
    ap.add_argument("--model", default="./models/nordic-job-matcher-4bit")
    ap.add_argument("--work-dir", type=Path, default=Path("./private_lora_data"))
    ap.add_argument("--adapter-path", type=Path, default=Path("./private_adapter"))
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    gold_jobs = json.loads(args.gold.read_text(encoding="utf-8")).get("jobs", [])
    rubric_text = args.rubric.read_text(encoding="utf-8")
    examples = build_chat_examples(gold_jobs, rubric_text)
    if not examples:
        print("No rated jobs found in calibration_gold.json", file=sys.stderr)
        return 1

    n_train, n_valid = write_mlx_dataset(examples, args.work_dir)
    cmd = build_lora_command(args.model, args.work_dir, args.adapter_path, iters=args.iters)
    print(f"Prepared {n_train} train + {n_valid} valid examples in {args.work_dir}")
    print("Command:", " ".join(cmd))
    if args.dry_run:
        return 0
    return subprocess.run(cmd).returncode


if __name__ == "__main__":
    raise SystemExit(main())

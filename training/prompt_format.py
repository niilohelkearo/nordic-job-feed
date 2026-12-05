"""Shared prompt formatting, key derivation and CONTRACT section 3 validation.

Train/inference parity: the distilled student is served by
``local_runner/mlx_scorer.py``. Every training example therefore uses the exact
chat messages that module builds (same SYSTEM_PROMPT, same user message
layout). ``build_user_message`` reproduces mlx_scorer's ``user_msg`` byte for
byte; tests/test_training_pipeline.py asserts the parity by running the real
``score_batch_mlx`` against a fake ``mlx_lm``.

CPU-only, stdlib only.
"""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # allow `python training/<script>.py`
    sys.path.insert(0, str(ROOT))

from local_runner.mlx_scorer import (  # noqa: E402  (re-exported on purpose)
    SYSTEM_PROMPT,
    extract_json_object,
    validate_and_normalize_prediction,
)

__all__ = [
    "SYSTEM_PROMPT",
    "extract_json_object",
    "validate_and_normalize_prediction",
    "build_user_message",
    "build_messages",
    "make_key",
    "item_from_doc",
    "validate_scoring",
    "overall_score",
    "SCORING_SCHEMA",
    "BODY_LIMIT",
]

BODY_LIMIT = 3500


def build_user_message(rubric_text: str, item: dict) -> str:
    """Byte-for-byte copy of the user message in mlx_scorer.score_batch_mlx."""
    return (
        f"## Candidate Rubric\n{rubric_text}\n\n"
        f"## Job Posting\n"
        f"Title: {item.get('title')}\n"
        f"Company: {item.get('company')}\n"
        f"Location: {item.get('location')}\n"
        f"Days Open: {item.get('days_open')} | Repost Count: {item.get('repost_count')}\n"
        f"Body:\n{(item.get('body') or item.get('description_snippet') or '')[:BODY_LIMIT]}\n"
    )


def build_messages(rubric_text: str, item: dict) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_message(rubric_text, item)},
    ]


def _slug(text: str | None, max_len: int = 40) -> str:
    s = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")
    return s[:max_len].strip("-")


def make_key(company: str | None, title: str | None) -> str:
    """Stable ``company_role-slug`` key (CONTRACT section 3)."""
    return f"{_slug(company) or 'unknown'}_{_slug(title, 60) or 'role'}"


def item_from_doc(doc: dict, days_open: int | None, repost_count: int | None) -> dict:
    """Corpus doc (CONTRACT section 2) -> mlx_scorer item dict."""
    return {
        "key": make_key(doc.get("company"), doc.get("title")),
        "title": doc.get("title"),
        "company": doc.get("company"),
        "location": doc.get("location"),
        "body": doc.get("body_clean") or "",
        "days_open": days_open,
        "repost_count": repost_count,
        "guard": "clean",
    }


# ---------------------------------------------------------------- section 3

VERDICTS = ("PASS", "FAIL", "FLAG")
GHOST = ("low", "medium", "high")
STATUSES = ("scored", "expired", "unreachable")
SCORE_KEYS = ("technical", "experience", "behavioral", "career")
REQUIRED_KEYS = (
    "status", "interest_iem", "requirements_match", "scores",
    "location_verdict", "language_verdict", "schedule_verdict",
    "ghost_risk", "ghost_signals", "deadline", "flags", "strengths", "gaps", "digest",
)
OPTIONAL_KEYS = ("key", "guard", "overall")

_INT = {"type": "integer", "minimum": 0, "maximum": 100}
_STR_LIST = {"type": "array", "items": {"type": "string"}}
# JSON schema sent to vLLM guided decoding (teacher output; key/guard added after).
SCORING_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": ["scored", "expired"]},
        "interest_iem": _INT,
        "requirements_match": _INT,
        "scores": {
            "type": "object",
            "properties": {k: _INT for k in SCORE_KEYS},
            "required": list(SCORE_KEYS),
            "additionalProperties": False,
        },
        "location_verdict": {"type": "string", "enum": list(VERDICTS)},
        "language_verdict": {"type": "string", "enum": list(VERDICTS)},
        "schedule_verdict": {"type": "string", "enum": list(VERDICTS)},
        "ghost_risk": {"type": "string", "enum": list(GHOST)},
        "ghost_signals": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
        "deadline": {"anyOf": [{"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}$"}, {"type": "null"}]},
        "flags": {"type": "array", "items": {"type": "string"}, "maxItems": 6},
        "strengths": {"type": "array", "items": {"type": "string"}, "maxItems": 5},
        "gaps": {"type": "array", "items": {"type": "string"}, "maxItems": 5},
        "digest": {"type": "string"},
    },
    "required": [k for k in REQUIRED_KEYS],
    "additionalProperties": False,
}


def _is_int100(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 100


def validate_scoring(obj: object, require_key: bool = False) -> list[str]:
    """Hand-written CONTRACT section 3 validator. Returns a list of errors (empty = valid)."""
    if not isinstance(obj, dict):
        return ["not a JSON object"]
    errs: list[str] = []
    for k in REQUIRED_KEYS:
        if k not in obj:
            errs.append(f"missing key: {k}")
    if require_key:
        for k in ("key", "guard"):
            if k not in obj:
                errs.append(f"missing key: {k}")
    for k in obj:
        if k not in REQUIRED_KEYS and k not in OPTIONAL_KEYS:
            errs.append(f"unknown key: {k}")
    if errs and any(e.startswith("missing") for e in errs):
        return errs

    if obj["status"] not in STATUSES:
        errs.append(f"bad status: {obj['status']!r}")
    for k in ("interest_iem", "requirements_match"):
        if not _is_int100(obj[k]):
            errs.append(f"{k} must be int 0-100: {obj[k]!r}")
    sc = obj["scores"]
    if not isinstance(sc, dict):
        errs.append("scores must be an object")
    else:
        for k in SCORE_KEYS:
            if k not in sc:
                errs.append(f"missing scores.{k}")
            elif not _is_int100(sc[k]):
                errs.append(f"scores.{k} must be int 0-100: {sc[k]!r}")
        for k in sc:
            if k not in SCORE_KEYS:
                errs.append(f"unknown scores.{k}")
    for k in ("location_verdict", "language_verdict", "schedule_verdict"):
        if obj[k] not in VERDICTS:
            errs.append(f"bad {k}: {obj[k]!r}")
    if obj["ghost_risk"] not in GHOST:
        errs.append(f"bad ghost_risk: {obj['ghost_risk']!r}")
    for k in ("ghost_signals", "flags", "strengths", "gaps"):
        v = obj[k]
        if not isinstance(v, list) or not all(isinstance(s, str) and s.strip() for s in v):
            errs.append(f"{k} must be a list of non-empty strings")
    if obj["ghost_risk"] in ("medium", "high") and not (
        isinstance(obj["ghost_signals"], list) and obj["ghost_signals"]
    ):
        errs.append("ghost_signals must be non-empty when ghost_risk != low")
    dl = obj["deadline"]
    if dl is not None:
        try:
            if not (isinstance(dl, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", dl)):
                raise ValueError
            date.fromisoformat(dl)
        except ValueError:
            errs.append(f"deadline must be ISO YYYY-MM-DD or null: {dl!r}")
    if not isinstance(obj["digest"], str) or not obj["digest"].strip():
        errs.append("digest must be a non-empty string")
    if "key" in obj and not (isinstance(obj["key"], str) and obj["key"]):
        errs.append("key must be a non-empty string")
    if "guard" in obj and not isinstance(obj["guard"], str):
        errs.append("guard must be a string")
    return errs


def overall_score(scores: dict) -> float:
    """CONTRACT section 3 weighted overall."""
    return round(
        0.30 * scores["technical"] + 0.25 * scores["experience"]
        + 0.15 * scores["behavioral"] + 0.30 * scores["career"], 1,
    )


def dumps_target(target: dict) -> str:
    return json.dumps(target, ensure_ascii=False)


def patch_qwen3_non_thinking_template(tokenizer: object) -> bool:
    """Make Qwen3's chat_template default to non-thinking unless enable_thinking=True is passed.

    Prevents trl completion-only loss prefix mismatches and bakes fast non-thinking JSON
    generation into exported 4-bit MLX tokenizers. Returns True if modified.
    """
    tmpl = getattr(tokenizer, "chat_template", None)
    if not isinstance(tmpl, str):
        return False
    old = "{%- if enable_thinking is defined and enable_thinking is false %}"
    new = "{%- if enable_thinking is not defined or enable_thinking is false %}"
    if old in tmpl:
        tokenizer.chat_template = tmpl.replace(old, new)  # type: ignore[attr-defined]
        return True
    return False

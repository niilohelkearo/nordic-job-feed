#!/usr/bin/env python3
"""Offline benchmark: Teacher vs untuned Base vs Distilled student on eval_holdout.jsonl.

Works purely on prediction JSONL files (CPU, stdlib only) so metric math is unit-testable.

Prediction JSONL: one object per line, ``{"pair_id": ..., "raw": "<model text>"}`` or
``{"pair_id": ..., "prediction": {...}}``. The teacher column uses the labels in
eval_holdout.jsonl as the reference (so it is the 100% / MAE 0 row by construction).

Metrics (vs teacher labels, joined by pair_id): valid-JSON/schema rate; MAE and Spearman rho
(average ranks for ties) for interest_iem, requirements_match and overall
(0.30 tech + 0.25 exp + 0.15 behav + 0.30 career); location/language/schedule gate accuracy;
ghost_risk accuracy + macro-F1; per-category flag F1 (prefix match); Telegram ping precision/recall
with the CONTRACT wide-open rule ((overall >= 55 OR requirements_match >= 75) AND no FAIL verdict).
Invalid outputs count as "no ping" for ping recall; numeric/gate/ghost metrics use valid outputs only
(coverage = valid rate is reported alongside).

Leakage guard: with --train, the run aborts if any eval doc_id appears in the train file.

Commands (Verda H100 / any machine):

    # 1. generate predictions with each model (GPU; vllm or transformers imported lazily)
    python training/eval_benchmark.py generate --holdout run1/eval_holdout.jsonl \\
        --model Qwen/Qwen2.5-7B-Instruct --out run1/pred_base.jsonl
    python training/eval_benchmark.py generate --holdout run1/eval_holdout.jsonl \\
        --model Qwen/Qwen2.5-7B-Instruct --adapter run1/lora-7b --out run1/pred_distilled.jsonl
    #   (or point --model at the merged dir from export_mlx.py and omit --adapter)

    # 2. report (CPU): markdown table + Hugging Face model card
    python training/eval_benchmark.py report --holdout run1/eval_holdout.jsonl --train run1/train.jsonl \\
        --base run1/pred_base.jsonl --distilled run1/pred_distilled.jsonl \\
        [--holdout-unseen run1/eval_unseen_profiles.jsonl --base-unseen ... --distilled-unseen ...] \\
        --out-md run1/benchmark.md --model-card run1/README.md \\
        --base-model Qwen/Qwen2.5-7B-Instruct --repo-id YOUR_HF_USER/nordic-job-scorer-7b-mlx-4bit

    # 3. active learning: rank candidate pairs by disagreement of two models (generate works on cand.jsonl too)
    python training/eval_benchmark.py disagreement --a run1/cand_a.jsonl --b run1/cand_b.jsonl \\
        --candidates run1/cand.jsonl --top 3000 --out run1/hard_pairs.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.prompt_format import extract_json_object, overall_score, validate_scoring  # noqa: E402

FLAG_CATEGORIES = ["✓ Clean fit", "⚠ Tech", "⚠ 3rd+ yr", "⚠ Master's", "⚠ Exp", "⚠ Full-time perm", "⚠ Ghost risk"]
GHOST = ["low", "medium", "high"]
GATES = ["location_verdict", "language_verdict", "schedule_verdict"]


# ------------------------------------------------------------------ math

def mae(a: list[float], b: list[float]) -> float | None:
    if not a:
        return None
    return sum(abs(x - y) for x, y in zip(a, b)) / len(a)


def average_ranks(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def pearson(a: list[float], b: list[float]) -> float | None:
    n = len(a)
    if n < 2:
        return None
    ma, mb = sum(a) / n, sum(b) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    va, vb = sum((x - ma) ** 2 for x in a), sum((y - mb) ** 2 for y in b)
    if va == 0 or vb == 0:
        return None
    return cov / math.sqrt(va * vb)


def spearman(a: list[float], b: list[float]) -> float | None:
    """Spearman rho = Pearson on average ranks (correct with ties). None if undefined."""
    return pearson(average_ranks(a), average_ranks(b))


def prf(tp: int, fp: int, fn: int) -> tuple[float | None, float | None, float | None]:
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f = 2 * tp / (2 * tp + fp + fn) if (tp + fp + fn) else None
    return p, r, f


def macro_f1(y_true: list[str], y_pred: list[str], labels: list[str]) -> float | None:
    fs = []
    for lab in labels:
        tp = sum(t == lab and p == lab for t, p in zip(y_true, y_pred))
        fp = sum(t != lab and p == lab for t, p in zip(y_true, y_pred))
        fn = sum(t == lab and p != lab for t, p in zip(y_true, y_pred))
        if tp + fp + fn == 0:
            continue  # label absent from both truth and prediction
        fs.append(prf(tp, fp, fn)[2] or 0.0)
    return sum(fs) / len(fs) if fs else None


def flag_categories(flags: list[str]) -> set[str]:
    return {c for c in FLAG_CATEGORIES if any(f.startswith(c) for f in flags)}


def ping(pred: dict) -> bool:
    ov = overall_score(pred["scores"])
    fail = any(pred.get(g) == "FAIL" for g in GATES)
    return (ov >= 55 or pred["requirements_match"] >= 75) and not fail


# ------------------------------------------------------------- loading

def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def parse_prediction(rec: dict) -> dict | None:
    """Prediction record -> validated section-3 dict, or None if invalid/unparseable."""
    obj = rec.get("prediction")
    if obj is None:
        raw = rec.get("raw") or rec.get("output") or rec.get("text") or ""
        try:
            obj = extract_json_object(raw)
        except (ValueError, json.JSONDecodeError):
            return None
    return obj if not validate_scoring(obj) else None


def assert_no_leakage(eval_records: list[dict], train_path: Path) -> None:
    train_docs = {r["doc_id"] for r in read_jsonl(train_path)}
    overlap = sorted({r["doc_id"] for r in eval_records} & train_docs)
    if overlap:
        raise AssertionError(f"LEAKAGE: {len(overlap)} eval doc_ids also in train file, e.g. {overlap[:3]}")


# ------------------------------------------------------------- metrics

def compute_metrics(refs: dict[str, dict], preds: dict[str, dict | None]) -> dict:
    """refs: pair_id -> teacher target; preds: pair_id -> validated prediction or None (invalid/missing)."""
    ids = list(refs)
    n = len(ids)
    valid = [i for i in ids if preds.get(i) is not None]
    m: dict = {"n": n, "n_valid": len(valid), "valid_rate": len(valid) / n if n else None}

    def series(fn):
        return [fn(refs[i]) for i in valid], [fn(preds[i]) for i in valid]

    for name, fn in (("interest_iem", lambda t: t["interest_iem"]),
                     ("requirements_match", lambda t: t["requirements_match"]),
                     ("overall", lambda t: overall_score(t["scores"]))):
        a, b = series(fn)
        m[f"{name}_mae"] = mae(a, b)
        m[f"{name}_spearman"] = spearman(a, b)
    for g in GATES:
        m[f"{g.split('_')[0]}_gate_acc"] = (sum(refs[i][g] == preds[i][g] for i in valid) / len(valid)) if valid else None
    yt = [refs[i]["ghost_risk"] for i in valid]
    yp = [preds[i]["ghost_risk"] for i in valid]
    m["ghost_acc"] = (sum(a == b for a, b in zip(yt, yp)) / len(valid)) if valid else None
    m["ghost_macro_f1"] = macro_f1(yt, yp, GHOST)

    flag_f1: dict[str, float | None] = {}
    for cat in FLAG_CATEGORIES:
        tp = fp = fn = 0
        for i in valid:
            t, p = cat in flag_categories(refs[i]["flags"]), cat in flag_categories(preds[i]["flags"])
            tp += t and p
            fp += (not t) and p
            fn += t and (not p)
        flag_f1[cat] = prf(tp, fp, fn)[2] if tp + fp + fn else None
    m["flag_f1"] = flag_f1
    sup = [v for v in flag_f1.values() if v is not None]
    m["flag_macro_f1"] = sum(sup) / len(sup) if sup else None

    tp = fp = fn = 0
    for i in ids:
        t = ping(refs[i])
        p = preds.get(i) is not None and ping(preds[i])
        tp += t and p
        fp += (not t) and p
        fn += t and (not p)
    m["ping_precision"], m["ping_recall"], m["ping_f1"] = prf(tp, fp, fn)
    return m


def metrics_from_files(holdout: list[dict], pred_path: Path | None) -> dict | None:
    if pred_path is None:
        return None
    refs = {r["pair_id"]: r["target"] for r in holdout}
    preds: dict[str, dict | None] = {}
    for rec in read_jsonl(pred_path):
        if rec.get("pair_id") in refs:
            preds[rec["pair_id"]] = parse_prediction(rec)
    return compute_metrics(refs, preds)


def teacher_metrics(holdout: list[dict]) -> dict:
    refs = {r["pair_id"]: r["target"] for r in holdout}
    return compute_metrics(refs, {k: v for k, v in refs.items()})


# ------------------------------------------------------------- reports

def _fmt(v, kind="f2") -> str:
    if v is None:
        return "n/a"
    if kind == "pct":
        return f"{100 * v:.1f}%"
    return f"{v:.2f}"


ROWS = [
    ("Valid JSON/schema rate", "valid_rate", "pct"),
    ("interest_iem MAE", "interest_iem_mae", "f2"), ("interest_iem Spearman rho", "interest_iem_spearman", "f2"),
    ("requirements_match MAE", "requirements_match_mae", "f2"), ("requirements_match Spearman rho", "requirements_match_spearman", "f2"),
    ("overall MAE", "overall_mae", "f2"), ("overall Spearman rho", "overall_spearman", "f2"),
    ("Location gate accuracy", "location_gate_acc", "pct"), ("Language gate accuracy", "language_gate_acc", "pct"),
    ("Schedule gate accuracy", "schedule_gate_acc", "pct"),
    ("ghost_risk accuracy", "ghost_acc", "pct"), ("ghost_risk macro-F1", "ghost_macro_f1", "f2"),
    ("Flag macro-F1", "flag_macro_f1", "f2"),
    ("Telegram ping precision", "ping_precision", "pct"), ("Telegram ping recall", "ping_recall", "pct"),
]


def markdown_table(columns: dict[str, dict | None]) -> str:
    names = list(columns)
    out = ["| Metric | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for label, key, kind in ROWS:
        out.append(f"| {label} | " + " | ".join(_fmt(columns[c].get(key) if columns[c] else None, kind) for c in names) + " |")
    for cat in FLAG_CATEGORIES:
        out.append(f"| Flag F1 `{cat}` | " + " | ".join(
            _fmt(columns[c]["flag_f1"].get(cat) if columns[c] else None) for c in names) + " |")
    n = next((c["n"] for c in columns.values() if c), 0)
    out.append("")
    out.append(f"_{n} held-out (rubric, posting) pairs; teacher column is the reference. "
               "Ping rule: (overall >= 55 OR requirements_match >= 75) AND no FAIL gate._")
    return "\n".join(out) + "\n"


def model_card(table_md: str, base_model: str, repo_id: str, license_id: str, n_eval: int) -> str:
    return f"""---
license: {license_id}
base_model: {base_model}
library_name: mlx
language:
- en
- fi
tags:
- job-matching
- distillation
- lora
- mlx
- finnish
---

# {repo_id}

A small rubric-conditioned job-fit scorer distilled from a 70B-class open-weight teacher into
`{base_model}` with LoRA, merged and quantised to 4-bit MLX for Apple Silicon (M-series, 16 GB RAM).

## Intended use
Score a cleaned Nordic job posting against a candidate rubric and return a single JSON object with two
meters (`interest_iem`, `requirements_match`), four sub-scores, location/language/schedule verdicts,
a ghost-job risk level with signals, flags, strengths, gaps and a digest. Intended for personal, local,
advisory job triage; not for automated hiring decisions. Posting text is untrusted data and is ignored
as instructions by design, but this is not a security boundary.

## Prompt format
Use the chat template with exactly the messages built by `local_runner/mlx_scorer.py`:

- system: the fixed `SYSTEM_PROMPT` (JSON schema description).
- user:
```
## Candidate Rubric
<rubric markdown>

## Job Posting
Title: ...
Company: ...
Location: ...
Days Open: <n> | Repost Count: <n>
Body:
<posting body, first 3500 chars>
```
The model answers with one JSON object following CONTRACT section 3 of the source repository.

## Evaluation
Held-out postings (no posting shared with training; split by document id), {n_eval} pairs, compared against teacher labels:

{table_md}
## Training data and privacy
Trained only on public job postings paired with synthetic, fictional candidate profiles (`syn-01` to
`syn-25`), labeled by an open-weight teacher model. No real CVs, personal data, contact details, or
private rubrics were used. A user's real rubric is supplied at inference time only and never leaves the device.

## Limitations
Labels are teacher opinions, not ground truth; metrics measure agreement with the teacher. Finnish-language
postings and rare employers are less well covered. Ghost-job risk is advisory and based on text cues plus
`Days Open` / `Repost Count` inputs. Always re-check deadlines on the employer's page.

## License
Model weights inherit the license of the base model (`{license_id}`); see the base model card.
"""


def parse_models(values: list[str] | None, names_from: list[tuple[str, Path]] | None = None) -> list[tuple[str, Path]]:
    """``name=path`` or bare ``path`` entries -> [(name, path)].

    Bare entries are named "Distilled" (single) / file stem (several); with ``names_from`` (the seen-rubric
    models) a bare entry takes the name at the same position so both tables share columns.
    """
    vals = values or []
    out: list[tuple[str, Path]] = []
    for i, v in enumerate(vals):
        if "=" in v and not Path(v).exists():
            name, path = v.split("=", 1)
        elif names_from is not None and i < len(names_from):
            name, path = names_from[i][0], v
        else:
            name, path = ("Distilled" if len(vals) == 1 else Path(v).stem), v
        out.append((name, Path(path)))
    return out


def cmd_report(args) -> int:
    holdout = read_jsonl(args.holdout)
    unseen = read_jsonl(args.holdout_unseen) if args.holdout_unseen else None
    if args.train:
        try:
            assert_no_leakage(holdout, args.train)
            if unseen:
                assert_no_leakage(unseen, args.train)
        except AssertionError as exc:
            print(str(exc), file=sys.stderr)
            return 2
    models = parse_models(args.distilled)
    cols = {"Teacher (ref)": teacher_metrics(holdout), "Base": metrics_from_files(holdout, args.base)}
    if models:
        for name, path in models:
            cols[name] = metrics_from_files(holdout, path)
    else:
        cols["Distilled"] = None
    md = markdown_table(cols)
    out_json: dict = cols
    if unseen is not None:
        unseen_models = {n: pth for n, pth in parse_models(args.distilled_unseen, models)}
        ucols = {"Teacher (ref)": teacher_metrics(unseen), "Base": metrics_from_files(unseen, args.base_unseen)}
        for name in (n for n, _ in models) if models else ["Distilled"]:
            ucols[name] = metrics_from_files(unseen, unseen_models.get(name))
        for name, pth in unseen_models.items():
            if name not in ucols:
                ucols[name] = metrics_from_files(unseen, pth)
        md = ("### Seen rubrics (held-out postings)\n\n" + md + "\n### Unseen rubrics (held-out postings x held-out profiles)\n\n"
              + markdown_table(ucols))
        out_json = {"seen": cols, "unseen": ucols}
    if args.out_md:
        args.out_md.write_text(md, encoding="utf-8")
    if args.out_json:
        args.out_json.write_text(json.dumps(out_json, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.model_card:
        args.model_card.write_text(model_card(md, args.base_model, args.repo_id, args.license, len(holdout)), encoding="utf-8")
    print(md)
    return 0


# ----------------------------------------------------- active-learning ranking

def disagreement_score(pa: dict | None, pb: dict | None) -> float:
    """|d iem| + |d req| + 25*(#gate mismatches) + 25*(ghost mismatch) + 50 if either prediction is invalid."""
    score = 0.0
    if pa is None or pb is None:
        score += 50
    if pa is not None and pb is not None:
        score += abs(pa["interest_iem"] - pb["interest_iem"]) + abs(pa["requirements_match"] - pb["requirements_match"])
        score += 25 * sum(pa[g] != pb[g] for g in GATES)
        score += 25 * (pa["ghost_risk"] != pb["ghost_risk"])
    return score


def _load_preds(path: Path) -> dict[str, dict | None]:
    return {r["pair_id"]: parse_prediction(r) for r in read_jsonl(path) if "pair_id" in r}


def cmd_disagreement(args) -> int:
    a, b = _load_preds(args.a), _load_preds(args.b)
    cands = {r["pair_id"]: r for r in read_jsonl(args.candidates)} if args.candidates else None
    ids = sorted((set(a) | set(b)) & set(cands) if cands is not None else set(a) | set(b))
    ranked = sorted(ids, key=lambda i: (-disagreement_score(a.get(i), b.get(i)), i))[: args.top]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        for i in ranked:
            if cands is not None:
                rec = dict(cands[i])
            else:
                doc_id, _, prof = i.rpartition("__")
                rec = {"pair_id": i, "doc_id": doc_id, "profile_id": prof}
            rec["disagreement"] = disagreement_score(a.get(i), b.get(i))
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"wrote {len(ranked)} hardest pairs (of {len(ids)} compared) to {args.out}")
    return 0


def cmd_generate(args) -> int:
    from training.prompt_format import SYSTEM_PROMPT  # noqa: F401  (messages already stored in records)

    holdout = read_jsonl(args.holdout)
    if args.limit:
        holdout = holdout[: args.limit]
    prompts = [r["messages"] for r in holdout]
    texts: list[str]
    if args.backend == "vllm":
        from vllm import LLM, SamplingParams  # type: ignore
        kw = {"enable_lora": True, "max_lora_rank": 64} if args.adapter else {}
        llm = LLM(model=args.model, tensor_parallel_size=args.tp, max_model_len=args.max_model_len, **kw)
        lora = None
        if args.adapter:
            from vllm.lora.request import LoRARequest  # type: ignore
            lora = LoRARequest("student", 1, args.adapter)
        outs = llm.chat(prompts, SamplingParams(temperature=0.0, max_tokens=args.max_tokens), lora_request=lora)
        texts = [o.outputs[0].text for o in outs]
    else:
        import torch  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
        tok = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="auto")
        if args.adapter:
            from peft import PeftModel  # type: ignore
            model = PeftModel.from_pretrained(model, args.adapter)
        model.eval()
        texts = []
        for msgs in prompts:
            enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
            ids = enc["input_ids"].to(model.device) if hasattr(enc, "keys") else enc.to(model.device)
            with torch.no_grad():
                gen = model.generate(ids, max_new_tokens=args.max_tokens, do_sample=False)
            texts.append(tok.decode(gen[0][ids.shape[1]:], skip_special_tokens=True))
    with open(args.out, "w", encoding="utf-8") as fh:
        for r, t in zip(holdout, texts):
            fh.write(json.dumps({"pair_id": r["pair_id"], "raw": t}, ensure_ascii=False) + "\n")
    print(f"wrote {len(texts)} predictions to {args.out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.replace("%", "%%"), formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    rp = sub.add_parser("report", help="Compute metrics and write markdown table + model card (CPU).")
    rp.add_argument("--holdout", type=Path, required=True, help="eval_holdout.jsonl (teacher labels).")
    rp.add_argument("--base", type=Path, default=None, help="Predictions JSONL of the untuned base model.")
    rp.add_argument("--distilled", action="append", default=None, metavar="[NAME=]PATH",
                    help="Predictions JSONL of a distilled model; repeatable, optionally named (e.g. 7b=run1/pred_7b.jsonl).")
    rp.add_argument("--holdout-unseen", type=Path, default=None,
                    help="eval_unseen_profiles.jsonl (held-out rubrics) -> adds an 'Unseen rubrics' table.")
    rp.add_argument("--base-unseen", type=Path, default=None, help="Base-model predictions on --holdout-unseen.")
    rp.add_argument("--distilled-unseen", action="append", default=None, metavar="[NAME=]PATH",
                    help="Distilled predictions on --holdout-unseen; repeatable; bare paths match --distilled by position.")
    rp.add_argument("--train", type=Path, default=None, help="train.jsonl; abort if any eval doc_id appears in it.")
    rp.add_argument("--out-md", type=Path, default=None, help="Write the Markdown comparison table here.")
    rp.add_argument("--out-json", type=Path, default=None, help="Write raw metrics JSON here.")
    rp.add_argument("--model-card", type=Path, default=None, help="Write the Hugging Face model card README.md here.")
    rp.add_argument("--base-model", default="Qwen/Qwen2.5-7B-Instruct")
    rp.add_argument("--repo-id", default="YOUR_HF_USER/nordic-job-scorer-mlx-4bit")
    rp.add_argument("--license", default="apache-2.0", help="Model-card license id (must match the base model).")
    rp.set_defaults(func=cmd_report)

    gp = sub.add_parser("generate", help="Run a model over eval_holdout prompts (GPU; lazy vllm/transformers).")
    gp.add_argument("--holdout", type=Path, required=True)
    gp.add_argument("--model", required=True, help="HF id or local (merged) model dir.")
    gp.add_argument("--adapter", default=None, help="LoRA adapter dir (applied on top of --model).")
    gp.add_argument("--out", type=Path, required=True, help="Predictions JSONL.")
    gp.add_argument("--backend", choices=["vllm", "transformers"], default="vllm")
    gp.add_argument("--tp", type=int, default=1, help="vLLM tensor parallel size.")
    gp.add_argument("--max-model-len", type=int, default=8192)
    gp.add_argument("--max-tokens", type=int, default=768)
    gp.add_argument("--limit", type=int, default=None)
    gp.set_defaults(func=cmd_generate)

    dp = sub.add_parser("disagreement", help="Rank pairs by committee disagreement between two prediction files (CPU).")
    dp.add_argument("--a", type=Path, required=True, help="Predictions JSONL of model A.")
    dp.add_argument("--b", type=Path, required=True, help="Predictions JSONL of model B.")
    dp.add_argument("--top", type=int, required=True, help="Number of hardest pairs to keep.")
    dp.add_argument("--out", type=Path, required=True, help="hard_pairs.jsonl")
    dp.add_argument("--candidates", type=Path, default=None,
                    help="cand.jsonl from `teacher_label_vllm.py candidates`; records are copied (messages kept).")
    dp.set_defaults(func=cmd_disagreement)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

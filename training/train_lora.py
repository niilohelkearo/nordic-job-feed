#!/usr/bin/env python3
"""LoRA SFT of the rubric-conditioned student (trl SFTTrainer + peft) on teacher labels.

Training data: ``train.jsonl`` / ``val.jsonl`` from ``teacher_label_vllm.py split``. Each example is
the plain inference chat (system, user) built by prompt_format -- identical to what
local_runner/mlx_scorer.py sends on-device -- plus an assistant turn ``json.dumps(target)``.
Loss is computed on the assistant completion only (prompt/completion dataset format).

Defaults: Qwen/Qwen2.5-7B-Instruct, r=32, alpha=64, dropout 0.05, all linear projections, lr 2e-4
cosine, 3% warmup, bf16, gradient checkpointing, flash_attention_2 if installed, max_seq_len 4096,
no packing. Qwen/Qwen3-4B is a smaller option (--base Qwen/Qwen3-4B).

Verda H100 launch (after `pip install -r training/requirements-gpu.txt`):

    # 1x H100 80GB (7B, ~10k examples, 2 epochs: roughly 1.5-3 GPU hours)
    python training/train_lora.py --train run1/train.jsonl --val run1/val.jsonl \\
        --out run1/lora-7b --base Qwen/Qwen2.5-7B-Instruct --epochs 2

    # 2x H100 (data parallel, ~2x faster)
    accelerate launch --num_processes 2 --mixed_precision bf16 training/train_lora.py \\
        --train run1/train.jsonl --val run1/val.jsonl --out run1/lora-7b
    #   equivalent: torchrun --nproc_per_node 2 training/train_lora.py ...

    # dry data conversion only (CPU, no GPU libraries needed)
    python training/train_lora.py --train run1/train.jsonl --out /tmp/x --convert-only /tmp/sft.jsonl

Per-device batch 4 x grad-accum 8 x num_processes gives the effective batch; the script divides
grad-accum by the process count (WORLD_SIZE) so 1x and 2x runs share the same effective batch of 32.
Loss is logged to <out>/loss_log.jsonl; pass --wandb for Weights & Biases.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.prompt_format import dumps_target, patch_qwen3_non_thinking_template  # noqa: E402

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
META_KEYS = ("key", "guard")


def assistant_text(target: dict, strip_meta: bool = False) -> str:
    t = {k: v for k, v in target.items() if not (strip_meta and k in META_KEYS)}
    return dumps_target(t)


def labeled_to_sft(record: dict, strip_meta: bool = False) -> dict:
    """labeled record -> {"messages": [system, user, assistant]} (full chat SFT record)."""
    msgs = [dict(m) for m in record["messages"]]
    if len(msgs) != 2 or [m["role"] for m in msgs] != ["system", "user"]:
        raise ValueError(f"expected [system,user] messages in {record.get('pair_id')}")
    msgs.append({"role": "assistant", "content": assistant_text(record["target"], strip_meta)})
    return {"messages": msgs}


def labeled_to_prompt_completion(record: dict, strip_meta: bool = False) -> dict:
    """Prompt/completion form used for completion-only loss (works with any chat template)."""
    return {
        "prompt": [dict(m) for m in record["messages"]],
        "completion": [{"role": "assistant", "content": assistant_text(record["target"], strip_meta)}],
    }


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def convert_file(src: Path, dst: Path, strip_meta: bool = False, prompt_completion: bool = False) -> int:
    fn = labeled_to_prompt_completion if prompt_completion else labeled_to_sft
    n = 0
    with open(dst, "w", encoding="utf-8") as fh:
        for r in read_jsonl(src):
            fh.write(json.dumps(fn(r, strip_meta), ensure_ascii=False) + "\n")
            n += 1
    return n


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.replace("%", "%%"), formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=Path, required=True, help="train.jsonl (labeled records).")
    ap.add_argument("--val", type=Path, default=None, help="val.jsonl for eval loss (optional).")
    ap.add_argument("--out", type=Path, required=True, help="Output dir for LoRA adapter, tokenizer and logs.")
    ap.add_argument("--base", default="Qwen/Qwen2.5-7B-Instruct", help="Base model (e.g. Qwen/Qwen3-4B).")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup-ratio", type=float, default=0.03)
    ap.add_argument("--batch-size", type=int, default=4, help="Per-device micro batch size.")
    ap.add_argument("--effective-batch", type=int, default=32, help="Global effective batch (grad-accum is derived).")
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--strip-meta", action="store_true",
                    help="Drop key/guard from the assistant JSON (they are derivable; mlx_scorer overwrites them).")
    ap.add_argument("--no-flash-attn", action="store_true", help="Use sdpa even if flash-attn is installed.")
    ap.add_argument("--keep-thinking", action="store_true", help="Keep Qwen3 default thinking mode instead of patching non-thinking.")
    ap.add_argument("--wandb", action="store_true", help="Report to Weights & Biases.")
    ap.add_argument("--wandb-project", default="nordic-job-distill")
    ap.add_argument("--max-train-examples", type=int, default=None, help="Cap examples (smoke test).")
    ap.add_argument("--convert-only", type=Path, default=None, metavar="OUT_JSONL",
                    help="Only write chat-SFT records for --train to OUT_JSONL and exit (CPU, no GPU libs).")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.convert_only:
        n = convert_file(args.train, args.convert_only, args.strip_meta)
        print(f"wrote {n} SFT records to {args.convert_only}")
        return 0

    # ---- GPU stack (lazy imports) ----
    import importlib.util
    import inspect

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
    from trl import SFTConfig, SFTTrainer

    args.out.mkdir(parents=True, exist_ok=True)
    world = int(os.environ.get("WORLD_SIZE", "1"))
    grad_accum = max(1, args.effective_batch // (args.batch_size * world))

    def load(path):
        recs = read_jsonl(path)
        if args.max_train_examples:
            recs = recs[: args.max_train_examples]
        return Dataset.from_list([labeled_to_prompt_completion(r, args.strip_meta) for r in recs])

    train_ds = load(args.train)
    val_ds = load(args.val) if args.val else None

    tok = AutoTokenizer.from_pretrained(args.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if "qwen3" in args.base.lower() and not args.keep_thinking:
        patch_qwen3_non_thinking_template(tok)
    attn = "flash_attention_2" if (importlib.util.find_spec("flash_attn") and not args.no_flash_attn) else "sdpa"
    model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.bfloat16, attn_implementation=attn)
    peft_cfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                          target_modules=LORA_TARGETS, bias="none", task_type="CAUSAL_LM")

    cfg_kwargs = dict(
        output_dir=str(args.out), num_train_epochs=args.epochs, learning_rate=args.lr, lr_scheduler_type="cosine",
        warmup_ratio=args.warmup_ratio, per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size, gradient_accumulation_steps=grad_accum, bf16=True,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        packing=False, completion_only_loss=True, logging_steps=10, save_strategy="epoch", save_total_limit=2,
        eval_strategy="epoch" if val_ds is not None else "no", seed=args.seed,
        report_to=["wandb"] if args.wandb else "none", run_name="distill-" + args.base.split("/")[-1],
    )
    params = inspect.signature(SFTConfig.__init__).parameters
    cfg_kwargs["max_length" if "max_length" in params else "max_seq_length"] = args.max_seq_len
    if not args.wandb:
        cfg_kwargs["report_to"] = "none"
    elif "WANDB_PROJECT" not in os.environ:
        os.environ["WANDB_PROJECT"] = args.wandb_project
    if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        cfg_kwargs = {k: v for k, v in cfg_kwargs.items() if k in params}

    class JsonLossLog(TrainerCallback):
        def on_log(self, a, state, control, logs=None, **kw):
            if logs and state.is_world_process_zero:
                with open(args.out / "loss_log.jsonl", "a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"step": state.global_step, **{k: v for k, v in logs.items()}}) + "\n")

    trainer_kwargs = dict(model=model, args=SFTConfig(**cfg_kwargs), train_dataset=train_ds, eval_dataset=val_ds,
                          peft_config=peft_cfg, callbacks=[JsonLossLog()])
    tparams = inspect.signature(SFTTrainer.__init__).parameters
    trainer_kwargs["processing_class" if "processing_class" in tparams else "tokenizer"] = tok
    trainer = SFTTrainer(**trainer_kwargs)
    trainer.train()
    trainer.save_model(str(args.out))
    tok.save_pretrained(str(args.out))
    (args.out / "train_args.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2))
    print(f"saved LoRA adapter to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

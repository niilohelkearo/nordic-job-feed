#!/usr/bin/env python3
"""Merge the LoRA adapter into the base model and export 4-bit MLX (+ optional GGUF, HF upload).

Steps (``--steps``, comma separated, default ``merge,mlx``):
  merge   peft merge_and_unload -> bf16 safetensors + tokenizer in --merged-dir   (GPU box or CPU, needs torch/peft)
  mlx     python -m mlx_lm convert --hf-path MERGED --mlx-path OUT -q --q-bits 4 --q-group-size 64
          MUST run on Apple Silicon (macOS arm64) with `pip install mlx-lm`. Either run the whole script
          on the Mac, or run `--steps merge` on Verda, download --merged-dir, then `--steps mlx` on the Mac.
          Expected 4-bit size: ~2.5 GB (4B) to ~4.5 GB (7B), fits an M4 with 16 GB RAM.
  gguf    optional llama.cpp fallback: convert_hf_to_gguf.py (f16) then llama-quantize Q4_K_M
  upload  optional `huggingface-cli upload REPO OUT` (needs `huggingface-cli login` / HF_TOKEN)

Launch examples:

    # On the Verda H100 box (merge only), then fetch the merged dir to the Mac
    python training/export_mlx.py --base Qwen/Qwen2.5-7B-Instruct --adapter run1/lora-7b \\
        --merged-dir run1/merged-7b --steps merge
    rsync -avz verda:run1/merged-7b/ ./merged-7b/

    # On the Mac (Apple Silicon)
    uv pip install mlx-lm
    python training/export_mlx.py --merged-dir ./merged-7b --mlx-out ./nordic-scorer-mlx-4bit --steps mlx
    # use it:  python local_runner/mlx_scorer.py --model ./nordic-scorer-mlx-4bit ...

    # GGUF fallback + upload (card from eval_benchmark.py report --model-card)
    python training/export_mlx.py --merged-dir run1/merged-7b --mlx-out out/mlx --steps gguf,upload \\
        --llama-cpp-dir ~/llama.cpp --gguf-out out/gguf --upload-repo YOUR_HF_USER/nordic-job-scorer-7b-mlx-4bit

    # print exact commands without running anything
    python training/export_mlx.py --base Qwen/Qwen2.5-7B-Instruct --adapter run1/lora-7b \\
        --merged-dir run1/merged-7b --mlx-out out/mlx --steps merge,mlx,gguf,upload --upload-repo U/R --dry-run
"""

from __future__ import annotations

import argparse
import importlib.util
import platform
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.prompt_format import patch_qwen3_non_thinking_template  # noqa: E402


# ------------------------------------------------------- pure command builders

def build_mlx_convert_cmd(merged_dir: str, mlx_out: str, q_bits: int = 4, q_group_size: int = 64,
                          python: str = "python") -> list[str]:
    return [python, "-m", "mlx_lm", "convert", "--hf-path", str(merged_dir), "--mlx-path", str(mlx_out),
            "-q", "--q-bits", str(q_bits), "--q-group-size", str(q_group_size)]


def build_gguf_cmds(llama_cpp_dir: str, merged_dir: str, gguf_out: str, quant: str = "Q4_K_M",
                    name: str = "model", python: str = "python") -> list[list[str]]:
    f16 = str(Path(gguf_out) / f"{name}-f16.gguf")
    q = str(Path(gguf_out) / f"{name}-{quant}.gguf")
    return [
        [python, str(Path(llama_cpp_dir) / "convert_hf_to_gguf.py"), str(merged_dir), "--outtype", "f16", "--outfile", f16],
        [str(Path(llama_cpp_dir) / "build" / "bin" / "llama-quantize"), f16, q, quant],
    ]


def build_upload_cmd(repo_id: str, local_dir: str, extra_path_in_repo: str | None = None) -> list[str]:
    cmd = ["huggingface-cli", "upload", repo_id, str(local_dir)]
    if extra_path_in_repo:
        cmd.append(extra_path_in_repo)
    return cmd


def is_apple_silicon() -> bool:
    return sys.platform == "darwin" and platform.machine() == "arm64"


def merge_lora(base: str, adapter: str, merged_dir: str) -> None:
    """Merge adapter into base weights (bf16) and save safetensors + tokenizer."""
    import torch  # type: ignore
    from peft import PeftModel  # type: ignore
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.save_pretrained(merged_dir, safe_serialization=True)
    tok = AutoTokenizer.from_pretrained(base)
    if "qwen3" in base.lower():
        patch_qwen3_non_thinking_template(tok)
    tok.save_pretrained(merged_dir)


def plan(args) -> list[tuple[str, list[str] | None]]:
    """Ordered (step, command) plan; command None means in-process python step (merge)."""
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    bad = set(steps) - {"merge", "mlx", "gguf", "upload"}
    if bad:
        raise SystemExit(f"unknown steps: {sorted(bad)}")
    out: list[tuple[str, list[str] | None]] = []
    for s in steps:
        if s == "merge":
            out.append(("merge", None))
        elif s == "mlx":
            out.append(("mlx", build_mlx_convert_cmd(args.merged_dir, args.mlx_out, args.q_bits, args.q_group_size, sys.executable)))
        elif s == "gguf":
            if not args.llama_cpp_dir:
                raise SystemExit("--llama-cpp-dir is required for the gguf step")
            for c in build_gguf_cmds(args.llama_cpp_dir, args.merged_dir, args.gguf_out, args.gguf_quant, python=sys.executable):
                out.append(("gguf", c))
        elif s == "upload":
            if not args.upload_repo:
                raise SystemExit("--upload-repo is required for the upload step")
            out.append(("upload", build_upload_cmd(args.upload_repo, args.mlx_out)))
    return out


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.replace("%", "%%"), formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="Qwen/Qwen2.5-7B-Instruct", help="Base model id/dir used for training.")
    ap.add_argument("--adapter", default=None, help="LoRA adapter dir from train_lora.py (merge step).")
    ap.add_argument("--merged-dir", default="merged", help="Where the merged bf16 model is written/read.")
    ap.add_argument("--mlx-out", default="mlx-4bit", help="Output dir for the 4-bit MLX model.")
    ap.add_argument("--q-bits", type=int, default=4)
    ap.add_argument("--q-group-size", type=int, default=64)
    ap.add_argument("--steps", default="merge,mlx", help="Comma list of: merge, mlx, gguf, upload.")
    ap.add_argument("--llama-cpp-dir", default=None, help="llama.cpp checkout (built) for the gguf step.")
    ap.add_argument("--gguf-out", default="gguf", help="Output dir for GGUF files.")
    ap.add_argument("--gguf-quant", default="Q4_K_M")
    ap.add_argument("--upload-repo", default=None, help="HF repo id for huggingface-cli upload (uploads --mlx-out).")
    ap.add_argument("--dry-run", action="store_true", help="Print the exact commands; run nothing.")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    steps = plan(args)
    for name, cmd in steps:
        if cmd is None:
            if not args.adapter:
                raise SystemExit("--adapter is required for the merge step")
            line = f"[python] merge_lora(base={args.base!r}, adapter={args.adapter!r}, merged_dir={args.merged_dir!r})"
        else:
            line = shlex.join(cmd)
        print(f"[{name}] {line}")
    if args.dry_run:
        return 0
    for name, cmd in steps:
        if name == "mlx" and not is_apple_silicon() and importlib.util.find_spec("mlx_lm") is None:
            print("ERROR: mlx-lm is not installed here. Install `mlx[cpu] mlx-lm` (Linux) or `mlx-lm` (Apple Silicon).",
                  file=sys.stderr)
            return 4
        if cmd is None:
            Path(args.merged_dir).mkdir(parents=True, exist_ok=True)
            merge_lora(args.base, args.adapter, args.merged_dir)
        else:
            if name == "gguf":
                Path(args.gguf_out).mkdir(parents=True, exist_ok=True)
            subprocess.run(cmd, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

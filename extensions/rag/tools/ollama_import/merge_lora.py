"""Merge the project chat LoRA into a new safetensors directory.

Reads base model and adapter without modifying them; writes only to --out.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]


def require(condition, message):
    # 不用 assert：python -O（或 PYTHONOPTIMIZE=1）会把 assert 整条移除，
    # 那样校验会被静默跳过，脚本仍会打印成功。
    if not condition:
        raise SystemExit(f"检查失败：{message}")


def _harden_stdio() -> None:
    """GBK 控制台下 print 含 emoji 的路径会抛 UnicodeEncodeError，这里改成替换。"""
    import sys

    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(errors="replace")
            except (OSError, ValueError):
                pass


def main() -> None:
    _harden_stdio()
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default=str(ROOT / "models" / "Qwen3-0.6B"))
    parser.add_argument("--adapter", default=str(ROOT / "output" / "chat_lora_20261029_221542_167"))
    parser.add_argument("--out", default=str(ROOT / "output" / "ollama_import" / "merged_chat_lora"))
    args = parser.parse_args()

    base, adapter, out = Path(args.base), Path(args.adapter), Path(args.out)
    require(base.is_dir() and adapter.is_dir(), f"base 或 adapter 目录不存在：{base} / {adapter}")
    out.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(base, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, trust_remote_code=False)
    model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    merged = model.merge_and_unload()
    merged.save_pretrained(out, safe_serialization=True)
    tokenizer.save_pretrained(out)

    weights = out / "model.safetensors"
    require(
        weights.is_file() and weights.stat().st_size > 1_000_000_000,
        f"合并权重异常：{weights}（期望存在且大于 1GB）",
    )
    print(f"merged -> {out} ({weights.stat().st_size} bytes)")


if __name__ == "__main__":
    main()

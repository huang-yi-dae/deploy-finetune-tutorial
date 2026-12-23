"""Create and exercise a tiny random Llama entirely offline; no pretrained claims."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (AutoModelForCausalLM, AutoTokenizer, LlamaConfig,
                          LlamaForCausalLM, PreTrainedTokenizerFast)

ROOT = Path(__file__).resolve().parents[1]
VOCAB = ["<pad>", "<unk>", "<eos>", "user", "assistant", ":", "hello", "world",
         "deploy", "fine", "tune", "model", "server", "lora", "gpu", "cpu", "test",
         "the", "a", "is", "are", "to", "and", "with", "small", "big", "fast", "slow",
         "good", "bad", "learn", "run", "code", "data", "token", "memory", "service", "量化", "微调", "部署"]

def prepare(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    backend = Tokenizer(WordLevel({word: i for i, word in enumerate(VOCAB)}, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>", unk_token="<unk>",
                                        eos_token="<eos>", model_max_length=128)
    tokenizer.save_pretrained(out)
    torch.manual_seed(42)
    config = LlamaConfig(vocab_size=len(VOCAB), hidden_size=64, intermediate_size=128,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4,
                         max_position_embeddings=128, bos_token_id=None, eos_token_id=2, pad_token_id=0)
    model = LlamaForCausalLM(config)
    model.save_pretrained(out, safe_serialization=True)
    (out / "PROVENANCE.json").write_text(json.dumps({"kind": "random-init", "seed": 42,
        "purpose": "offline computation-chain smoke test", "pretrained": False}, indent=2), encoding="utf-8")
    print(f"prepared random tiny model -> {out}; parameters={sum(p.numel() for p in model.parameters()):,}")

def load(path: Path, adapter: str | None = None):
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, local_files_only=True)
    model.eval()
    return tokenizer, model

def main():
    p = argparse.ArgumentParser(); sub = p.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare"); prep.add_argument("--out", default=str(ROOT / ".runtime/models/tiny-llama"))
    for name in ["inspect", "generate", "benchmark"]:
        q = sub.add_parser(name); q.add_argument("--model", default=str(ROOT / ".runtime/models/tiny-llama"))
        q.add_argument("--adapter"); q.add_argument("--device", default="cpu"); q.add_argument("--text", default="user: hello")
        q.add_argument("--max-new-tokens", type=int, default=8); q.add_argument("--runs", type=int, default=3)
    args = p.parse_args()
    if args.command == "prepare": prepare(Path(args.out)); return
    tokenizer, model = load(Path(args.model), args.adapter)
    model.to(args.device)
    encoded = tokenizer(args.text, return_tensors="pt").to(args.device)
    if args.command == "inspect":
        with torch.no_grad(): logits = model(**encoded).logits
        print(json.dumps({"parameters": sum(x.numel() for x in model.parameters()),
                          "input_shape": list(encoded["input_ids"].shape), "logits_shape": list(logits.shape),
                          "device": str(next(model.parameters()).device)}, indent=2)); return
    if args.command == "benchmark":
        durations = []
        with torch.no_grad():
            for _ in range(args.runs):
                start = time.perf_counter(); model.generate(**encoded, max_new_tokens=args.max_new_tokens, do_sample=False)
                durations.append((time.perf_counter() - start) * 1000)
        print(json.dumps({"runs_ms": [round(x, 2) for x in durations],
                          "mean_ms": round(sum(durations)/len(durations), 2), "device": args.device}, indent=2)); return
    with torch.no_grad(): output = model.generate(**encoded, max_new_tokens=args.max_new_tokens, do_sample=False)
    print(tokenizer.decode(output[0], skip_special_tokens=True))

if __name__ == "__main__": main()

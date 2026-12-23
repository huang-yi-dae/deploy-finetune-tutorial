"""Merge a local PEFT adapter into a new model directory; never modifies base or adapter."""
import argparse, json
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

def main():
    p=argparse.ArgumentParser(); p.add_argument("--base",default=".runtime/models/tiny-llama")
    p.add_argument("--adapter",default=".runtime/output/lora-cpu"); p.add_argument("--out",default=".runtime/models/tiny-llama-merged")
    args=p.parse_args(); out=Path(args.out)
    if out.exists(): raise SystemExit(f"Refusing to overwrite {out}")
    tokenizer=AutoTokenizer.from_pretrained(args.base,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(args.base,local_files_only=True)
    merged=PeftModel.from_pretrained(model,args.adapter,local_files_only=True).merge_and_unload().eval()
    out.mkdir(parents=True); merged.save_pretrained(out,safe_serialization=True); tokenizer.save_pretrained(out)
    print(json.dumps({"status":"passed","output":str(out),"parameters":sum(p.numel() for p in merged.parameters())},indent=2))
if __name__=="__main__": main()

"""Real CPU/GPU LoRA SFT smoke training on local JSONL; no downloads."""
from __future__ import annotations
import argparse, json, math, random, time
from pathlib import Path
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from data_lab import read_jsonl

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(); p.add_argument("--config",default="configs/train_lora_cpu.json"); args=p.parse_args()
    cfg=json.loads(Path(args.config).read_text(encoding="utf-8"))
    for key in ["model","train_data","max_length","max_steps","learning_rate"]: cfg[key]=cfg[key]
    model_path=Path(cfg["model"]); model_path=model_path if model_path.is_absolute() else ROOT/model_path
    out=Path(cfg["output"]); out=out if out.is_absolute() else ROOT/out
    if out.exists(): raise SystemExit(f"Refusing to overwrite existing output: {out}")
    out.mkdir(parents=True)
    random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
    if tokenizer.pad_token_id is None: tokenizer.pad_token=tokenizer.eos_token
    model=AutoModelForCausalLM.from_pretrained(model_path,local_files_only=True)
    lora=LoraConfig(r=cfg["rank"],lora_alpha=cfg["alpha"],lora_dropout=cfg["dropout"],bias="none",
                    task_type="CAUSAL_LM",target_modules=["q_proj","v_proj"])
    model=get_peft_model(model,lora); model.to(device); model.train()
    rows=read_jsonl(Path(cfg["train_data"]))
    optimizer=torch.optim.AdamW((x for x in model.parameters() if x.requires_grad),lr=cfg["learning_rate"])
    metrics=[]; start=time.perf_counter()
    for step in range(cfg["max_steps"]):
        row=rows[step%len(rows)]; prompt=tokenizer(row["prompt"],add_special_tokens=False)["input_ids"]
        response=tokenizer(" "+row["response"],add_special_tokens=False)["input_ids"]
        ids=(prompt+response)[:cfg["max_length"]]
        labels=([-100]*len(prompt)+response)[:cfg["max_length"]]
        batch={"input_ids":torch.tensor([ids]),"attention_mask":torch.ones(1,len(ids),dtype=torch.long),"labels":torch.tensor([labels])}
        batch={k:v.to(device) for k,v in batch.items()}
        optimizer.zero_grad(set_to_none=True); loss=model(**batch).loss; loss.backward()
        torch.nn.utils.clip_grad_norm_((x for x in model.parameters() if x.requires_grad),1.0); optimizer.step()
        record={"step":step+1,"loss":round(loss.item(),6)}; metrics.append(record); print(json.dumps(record),flush=True)
    model.save_pretrained(out); tokenizer.save_pretrained(out)
    report={"status":"passed","backend":str(device),"steps":cfg["max_steps"],
            "trainable_parameters":sum(x.numel() for x in model.parameters() if x.requires_grad),
            "all_parameters":sum(x.numel() for x in model.parameters()),"elapsed_seconds":round(time.perf_counter()-start,3),
            "metrics":metrics,"note":"随机微型模型，仅验证 LoRA 训练链路，不评价语言质量。"}
    (out/"train_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=="__main__": main()

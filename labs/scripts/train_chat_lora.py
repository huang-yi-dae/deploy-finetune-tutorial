"""CPU-friendly chat LoRA SFT for a real local instruct model."""
import argparse, json, random, time
from collections import Counter
from pathlib import Path
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
ROOT=Path(__file__).resolve().parents[1]

def read_rows(path): return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
def main():
    p=argparse.ArgumentParser(); p.add_argument("--config",default="configs/train_qwen_lora_cpu.json"); args=p.parse_args()
    cfg=json.loads(Path(args.config).read_text(encoding="utf-8")); model_path=Path(cfg["model"]); model_path=model_path if model_path.is_absolute() else ROOT/model_path
    out=Path(cfg["output"]); out=out if out.is_absolute() else ROOT/out
    if out.exists(): raise SystemExit(f"Refusing to overwrite {out}")
    random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
    tokenizer=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(model_path,local_files_only=True,dtype=torch.float32)
    model=get_peft_model(model,LoraConfig(r=cfg["rank"],lora_alpha=cfg["alpha"],lora_dropout=cfg["dropout"],bias="none",task_type="CAUSAL_LM",target_modules=["q_proj","v_proj"]))
    model.train(); rows=read_rows(Path(cfg["train_data"])); optimizer=torch.optim.AdamW((x for x in model.parameters() if x.requires_grad),lr=cfg["learning_rate"])
    metrics=[]; start=time.perf_counter()
    for step in range(cfg["max_steps"]):
        row=rows[step%len(rows)]
        prompt=tokenizer.apply_chat_template([{"role":"user","content":row["prompt"]}],tokenize=False,add_generation_prompt=True)
        prompt_ids=tokenizer(prompt,add_special_tokens=False)["input_ids"]
        response_ids=tokenizer(row["response"]+tokenizer.eos_token,add_special_tokens=False)["input_ids"]
        ids=(prompt_ids+response_ids)[:cfg["max_length"]]; labels=([-100]*len(prompt_ids)+response_ids)[:cfg["max_length"]]
        batch={"input_ids":torch.tensor([ids]),"attention_mask":torch.ones(1,len(ids),dtype=torch.long),"labels":torch.tensor([labels])}
        optimizer.zero_grad(set_to_none=True); loss=model(**batch).loss; loss.backward(); torch.nn.utils.clip_grad_norm_((x for x in model.parameters() if x.requires_grad),1.0); optimizer.step()
        metrics.append({"step":step+1,"loss":round(loss.item(),6)}); print(json.dumps(metrics[-1]),flush=True)
    out.mkdir(parents=True); model.save_pretrained(out); tokenizer.save_pretrained(out)
    used=[rows[i%len(rows)] for i in range(cfg["max_steps"])]; item_counts=Counter(r.get("source_id","unknown") for r in used); all_items={r.get("source_id","unknown") for r in rows}
    coverage={"generated_rows":len(rows),"generated_items":len(all_items),"actually_used_rows":len(used),"actually_used_items":len(item_counts),"used_item_counts":dict(item_counts),"unused_items":sorted(all_items-set(item_counts))}
    report={"status":"passed","model":cfg["model"],"backend":"cpu","steps":cfg["max_steps"],"metrics":metrics,"coverage":coverage,
            "trainable_parameters":sum(x.numel() for x in model.parameters() if x.requires_grad),"all_parameters":sum(x.numel() for x in model.parameters()),
            "elapsed_seconds":round(time.perf_counter()-start,3),"note":"真实 Qwen2.5-0.5B-Instruct，少量CPU LoRA，不宣称通用能力提升。"}
    (out/"train_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8"); print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=="__main__": main()

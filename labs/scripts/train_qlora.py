"""Real 4-bit QLoRA SFT on a local tiny Llama; no model downloads."""
import argparse, json, random, time
from pathlib import Path
import torch
from peft import LoraConfig, prepare_model_for_kbit_training, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from data_lab import read_jsonl
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(); p.add_argument("--config",default="configs/train_qlora_tiny_gpu.json"); args=p.parse_args()
    cfg=json.loads(Path(args.config).read_text(encoding="utf-8"))
    if not torch.cuda.is_available(): raise SystemExit("CUDA unavailable; QLoRA remains unverified")
    try:
        import bitsandbytes as bnb
    except ImportError as exc: raise SystemExit("bitsandbytes unavailable; QLoRA remains unverified") from exc
    model_path=Path(cfg["model"]); model_path=model_path if model_path.is_absolute() else ROOT/model_path
    out=Path(cfg["output"]); out=out if out.is_absolute() else ROOT/out
    if out.exists(): raise SystemExit(f"Refusing to overwrite {out}")
    random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
    tokenizer=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16)
    model=AutoModelForCausalLM.from_pretrained(model_path,local_files_only=True,quantization_config=quant,device_map="cuda")
    model=prepare_model_for_kbit_training(model)
    model=get_peft_model(model,LoraConfig(r=cfg["rank"],lora_alpha=cfg["alpha"],lora_dropout=cfg["dropout"],bias="none",task_type="CAUSAL_LM",target_modules=["q_proj","v_proj"]))
    model.train(); rows=read_jsonl(Path(cfg["train_data"])); optimizer=torch.optim.AdamW((x for x in model.parameters() if x.requires_grad),lr=cfg["learning_rate"])
    metrics=[]; start=time.perf_counter(); torch.cuda.reset_peak_memory_stats()
    for step in range(cfg["max_steps"]):
        row=rows[step%len(rows)]; prompt=tokenizer(row["prompt"],add_special_tokens=False)["input_ids"]
        response=tokenizer(" "+row["response"],add_special_tokens=False)["input_ids"]; ids=(prompt+response)[:cfg["max_length"]]
        labels=([-100]*len(prompt)+response)[:cfg["max_length"]]
        batch={"input_ids":torch.tensor([ids],device="cuda"),"attention_mask":torch.ones(1,len(ids),dtype=torch.long,device="cuda"),"labels":torch.tensor([labels],device="cuda")}
        optimizer.zero_grad(set_to_none=True); loss=model(**batch).loss; loss.backward(); torch.nn.utils.clip_grad_norm_((x for x in model.parameters() if x.requires_grad),1.0); optimizer.step()
        metrics.append({"step":step+1,"loss":round(loss.item(),6)}); print(json.dumps(metrics[-1]),flush=True)
    out.mkdir(parents=True); model.save_pretrained(out); tokenizer.save_pretrained(out)
    report={"status":"passed","backend":"cuda","device":torch.cuda.get_device_name(0),"bitsandbytes":bnb.__version__,
            "trainable_parameters":sum(x.numel() for x in model.parameters() if x.requires_grad),"metrics":metrics,
            "elapsed_seconds":round(time.perf_counter()-start,3),"peak_allocated_bytes":torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes":torch.cuda.max_memory_reserved(),"note":"微型随机模型真实4bit QLoRA，不评价语言质量。"}
    (out/"train_report.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8"); print(json.dumps(report,indent=2))
if __name__=="__main__": main()

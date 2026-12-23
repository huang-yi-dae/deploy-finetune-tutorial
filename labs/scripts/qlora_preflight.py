"""Structure-check a 4-bit QLoRA config. Does not download weights or claim GPU readiness."""
import argparse, importlib.util, json
from pathlib import Path
REQUIRED={"model","load_in_4bit","quantization_nf4","double_quant","bnb_4bit_quant_type","gradient_checkpointing"}
def main():
    p=argparse.ArgumentParser(); p.add_argument("--config",default="configs/train_qlora_24gb.json")
    p.add_argument("--require-ready",action="store_true"); args=p.parse_args(); cfg=json.loads(Path(args.config).read_text(encoding="utf-8"))
    missing=sorted(REQUIRED-set(cfg)); errors=[]
    if missing: errors.append("missing keys: "+", ".join(missing))
    if cfg.get("bnb_4bit_quant_type")!="nf4": errors.append("bnb_4bit_quant_type must be nf4")
    import torch
    cuda=torch.cuda.is_available(); bnb=importlib.util.find_spec("bitsandbytes") is not None
    report={"status":"structure_valid" if not errors else "invalid","missing":missing,"cuda_available":cuda,
            "bitsandbytes_installed":bnb,"runtime_ready":cuda and bnb,"verification":"结构验证",
            "note":"config 字段检查不是 QLoRA 运行验证；Windows 原生 bitsandbytes 支持未验证。"}
    print(json.dumps(report,ensure_ascii=False,indent=2))
    if errors or (args.require_ready and not report["runtime_ready"]): raise SystemExit(1)
if __name__=="__main__": main()

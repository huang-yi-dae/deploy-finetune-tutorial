"""Real CUDA inference and peak-memory measurement for the local tiny model."""
import argparse, json, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

def main():
    p=argparse.ArgumentParser(); p.add_argument("--model",default=".runtime/models/tiny-llama")
    p.add_argument("--out",default=".runs/gpu-inference.json"); p.add_argument("--runs",type=int,default=5)
    args=p.parse_args()
    if not torch.cuda.is_available(): raise SystemExit("CUDA unavailable; GPU path remains unverified")
    tokenizer=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True).to("cuda").eval()
    records=[]
    for seq in [8,32,128]:
        text=" ".join(["hello"]*seq); inputs=tokenizer(text,return_tensors="pt",truncation=True,max_length=128).to("cuda")
        torch.cuda.reset_peak_memory_stats(); times=[]
        with torch.no_grad():
            for _ in range(args.runs):
                torch.cuda.synchronize(); start=time.perf_counter(); model(**inputs); torch.cuda.synchronize(); times.append((time.perf_counter()-start)*1000)
        records.append({"input_tokens":inputs["input_ids"].shape[1],"mean_ms":round(sum(times)/len(times),3),
                        "peak_allocated_bytes":torch.cuda.max_memory_allocated(),"peak_reserved_bytes":torch.cuda.max_memory_reserved()})
    result={"status":"passed","device":torch.cuda.get_device_name(0),"torch":torch.__version__,"records":records,
            "note":"微型随机模型实测，用于校准 API 与显存记录方法，不代表大模型峰值。"}
    out=Path(args.out); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8"); print(json.dumps(result,indent=2))
if __name__=="__main__": main()

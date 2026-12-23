"""Deterministic exact-match evaluation of local base or adapter outputs."""
import argparse, json, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from data_lab import read_jsonl

def main():
    p=argparse.ArgumentParser(); p.add_argument("--model",default=".runtime/models/tiny-llama"); p.add_argument("--adapter")
    p.add_argument("--data",default="data/sft_valid.jsonl"); p.add_argument("--max-new-tokens",type=int,default=6)
    p.add_argument("--out",default=".runs/eval.json"); args=p.parse_args()
    tokenizer=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True)
    if args.adapter: model=PeftModel.from_pretrained(model,args.adapter,local_files_only=True)
    model.eval(); records=[]
    for row in read_jsonl(Path(args.data)):
        inputs=tokenizer(row["prompt"],return_tensors="pt"); start=time.perf_counter()
        with torch.no_grad(): ids=model.generate(**inputs,max_new_tokens=args.max_new_tokens,do_sample=False)
        prediction=tokenizer.decode(ids[0,inputs["input_ids"].shape[1]:],skip_special_tokens=True).strip()
        records.append({"prompt":row["prompt"],"target":row["response"],"prediction":prediction,
                        "exact_match":prediction==row["response"],"latency_ms":round((time.perf_counter()-start)*1000,2)})
    result={"status":"passed","samples":len(records),"exact_match":sum(r["exact_match"] for r in records),
            "accuracy":sum(r["exact_match"] for r in records)/len(records),"records":records,
            "note":"随机模型准确率预期很低；这里验收评测代码，不宣称模型效果。"}
    out=Path(args.out); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="records"},ensure_ascii=False,indent=2))
if __name__=="__main__": main()

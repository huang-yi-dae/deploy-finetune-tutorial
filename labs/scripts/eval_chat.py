"""Evaluate base or adapter chat model with normalized exact match and character F1."""
import argparse, json, re, time
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

def norm(text): return re.sub(r"\s+","",text).strip()
def char_f1(a,b):
    a,b=norm(a),norm(b)
    if not a or not b: return float(a==b)
    common=sum(min(a.count(c),b.count(c)) for c in set(a)); return 2*common/(len(a)+len(b))
def main():
    p=argparse.ArgumentParser(); p.add_argument("--model",default=".runtime/models/Qwen2.5-0.5B-Instruct"); p.add_argument("--adapter")
    p.add_argument("--data",default="data/rag_sft_valid.jsonl"); p.add_argument("--out",default=".runs/eval-qwen.json"); p.add_argument("--max-new-tokens",type=int,default=48)
    args=p.parse_args(); tokenizer=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,dtype=torch.float32)
    if args.adapter: model=PeftModel.from_pretrained(model,args.adapter,local_files_only=True)
    model.eval(); rows=[json.loads(x) for x in Path(args.data).read_text(encoding="utf-8").splitlines() if x.strip()]; records=[]; eval_start=time.perf_counter()
    for row in rows:
        prompt=tokenizer.apply_chat_template([{"role":"user","content":row["prompt"]}],tokenize=False,add_generation_prompt=True)
        inputs=tokenizer(prompt,return_tensors="pt"); start=time.perf_counter()
        with torch.no_grad(): ids=model.generate(**inputs,max_new_tokens=args.max_new_tokens,do_sample=False)
        prediction=tokenizer.decode(ids[0,inputs["input_ids"].shape[1]:],skip_special_tokens=True).strip()
        records.append({"source_id":row.get("source_id"),"target":row["response"],"prediction":prediction,
                        "normalized_exact_match":norm(prediction)==norm(row["response"]),"char_f1":round(char_f1(prediction,row["response"]),4),
                        "latency_ms":round((time.perf_counter()-start)*1000,2)})
    result={"status":"passed","model":args.model,"adapter":args.adapter,"samples":len(records),"elapsed_seconds":round(time.perf_counter()-eval_start,3),
            "normalized_exact_match":sum(r["normalized_exact_match"] for r in records),"accuracy":sum(r["normalized_exact_match"] for r in records)/len(records),
            "mean_char_f1":round(sum(r["char_f1"] for r in records)/len(records),4),"records":records,
            "note":f"{len(records)}条公开演示语料留出集，仅作链路与示例评测，不代表通用能力。"}
    out=Path(args.out); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="records"},ensure_ascii=False,indent=2))
if __name__=="__main__": main()

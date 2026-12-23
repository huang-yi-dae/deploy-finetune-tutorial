"""Validate JSONL SFT data without loading a model."""
import argparse, hashlib, json
from pathlib import Path

def read_jsonl(path):
    rows=[]
    for line_no,line in enumerate(path.read_text(encoding="utf-8").splitlines(),1):
        if not line.strip(): continue
        row=json.loads(line)
        if set(row)!={"prompt","response"}: raise ValueError(f"{path}:{line_no}: keys must be prompt,response")
        if not all(isinstance(row[k],str) and row[k].strip() for k in row): raise ValueError(f"{path}:{line_no}: empty value")
        rows.append(row)
    if not rows: raise ValueError(f"{path}: empty")
    return rows

def validate(train, valid):
    problems=[]; stats={}
    for name,path in [("train",train),("valid",valid)]:
        rows=read_jsonl(path); prompts=[r["prompt"] for r in rows]
        if len(prompts)!=len(set(prompts)): problems.append(f"{name}: duplicate prompts")
        stats[name]={"rows":len(rows),"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                     "max_prompt_chars":max(map(len,prompts)),"max_response_chars":max(len(r["response"]) for r in rows)}
    overlap=set(r["prompt"] for r in read_jsonl(train)) & set(r["prompt"] for r in read_jsonl(valid))
    if overlap: problems.append(f"train/valid prompt leakage: {len(overlap)}")
    stats["status"]="passed" if not problems else "failed"; stats["problems"]=problems
    return stats

def main():
    p=argparse.ArgumentParser(); p.add_argument("--train",default="data/sft_train.jsonl"); p.add_argument("--valid",default="data/sft_valid.jsonl")
    args=p.parse_args(); result=validate(Path(args.train),Path(args.valid)); print(json.dumps(result,ensure_ascii=False,indent=2))
    if result["status"]!="passed": raise SystemExit(1)
if __name__=="__main__": main()

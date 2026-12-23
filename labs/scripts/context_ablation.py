"""Small with/without-context probe on truly untrained items and unseen question forms."""
import argparse,json,re,time
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM,AutoTokenizer
CASES=[
 {"source_id":"identity-1","question":"别人见到我时应该怎么叫我？","context":"本人叫阿岚，助手称呼为阿岚。","expected":"阿岚"},
 {"source_id":"preferences-2","question":"我周末通常做什么运动？","context":"周末常去示例山徒步。","expected":"徒步"}
]
def norm(s):return re.sub(r"\s+","",s).strip()
def main():
    p=argparse.ArgumentParser();p.add_argument("--model",default=".runtime/models/Qwen2.5-0.5B-Instruct");p.add_argument("--adapter",default=".runtime/output/qwen25-0.5b-lora-24")
    p.add_argument("--out",default=".runs/context-ablation.json");p.add_argument("--max-new-tokens",type=int,default=24);args=p.parse_args()
    tokenizer=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    base=AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,dtype=torch.float32)
    lora_base=AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,dtype=torch.float32)
    lora=PeftModel.from_pretrained(lora_base,args.adapter,local_files_only=True)
    assert lora is not base and lora_base is not base
    probe=tokenizer("context probe",return_tensors="pt")
    with torch.no_grad():
        base_logits=base(**probe).logits;lora_logits=lora(**probe).logits
    logit_diff=(base_logits-lora_logits).abs().max().item()
    if logit_diff==0: raise SystemExit("Base and LoRA logits are identical; adapter may not be loaded")
    records=[]
    for model_name,model in [("base",base),("lora24",lora)]:
        model.eval()
        for case in CASES:
            for with_context in [False,True]:
                user=case["question"] if not with_context else f"上下文：{case['context']}\n问题：{case['question']}\n请只根据上下文回答。"
                prompt=tokenizer.apply_chat_template([{"role":"user","content":user}],tokenize=False,add_generation_prompt=True);inputs=tokenizer(prompt,return_tensors="pt");start=time.perf_counter()
                with torch.no_grad():ids=model.generate(**inputs,max_new_tokens=args.max_new_tokens,do_sample=False)
                prediction=tokenizer.decode(ids[0,inputs["input_ids"].shape[1]:],skip_special_tokens=True).strip()
                records.append({"model":model_name,"source_id":case["source_id"],"with_context":with_context,"question":case["question"],"prediction":prediction,
                                "correct_fact":norm(case["expected"]) in norm(prediction),"latency_ms":round((time.perf_counter()-start)*1000,2)})
    result={"status":"passed","samples":len(records),"max_new_tokens":args.max_new_tokens,
            "base_is_clean":True,"lora_active_adapter":lora.active_adapter,"max_abs_logit_diff":logit_diff,
            "adapter_rank":lora.peft_config["default"].r,"adapter_target_modules":list(lora.peft_config["default"].target_modules),"records":records,
            "note":"identity-1 与 preferences-2 均未参与24步训练；问题形式与训练模板不同。只做机制探测，不做统计外推。"}
    out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8");print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=="__main__":main()

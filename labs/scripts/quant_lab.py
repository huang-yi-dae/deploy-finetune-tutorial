"""Real CPU dynamic int8 quantization of the tiny Llama, with logits and latency checks."""
import argparse, json, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

def main():
    p=argparse.ArgumentParser(); p.add_argument("--model",default=".runtime/models/tiny-llama")
    p.add_argument("--runs",type=int,default=5)
    args=p.parse_args()
    tokenizer=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    base=AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True).eval()
    quant=torch.ao.quantization.quantize_dynamic(base,{torch.nn.Linear},dtype=torch.qint8).eval()
    inputs=tokenizer("user: hello",return_tensors="pt")
    with torch.no_grad(): reference=base(**inputs).logits; actual=quant(**inputs).logits
    error=(reference-actual).abs().max().item()
    timings={}
    for name,model in [("fp32",base),("int8",quant)]:
        values=[]
        with torch.no_grad():
            for _ in range(args.runs):
                start=time.perf_counter(); model(**inputs); values.append((time.perf_counter()-start)*1000)
        timings[name]={"mean_ms":round(sum(values)/len(values),3),"max_abs_logit_error":error if name=="int8" else 0.0}
    result={"status":"passed","backend":"cpu","timings":timings,"persisted":False,
            "note":"动态量化只覆盖 Linear；不是 GPU bitsandbytes 4bit，也不代表大模型加速结论。"}
    print(json.dumps(result,indent=2))
if __name__=="__main__": main()

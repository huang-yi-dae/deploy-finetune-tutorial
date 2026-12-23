"""Local-only FastAPI server for base, adapter, or merged causal LM."""
from __future__ import annotations
import argparse, json, os, threading, time
from pathlib import Path
import anyio
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer, StoppingCriteria, StoppingCriteriaList

class GenerateRequest(BaseModel):
    text: str = Field(min_length=1, max_length=4096)
    max_new_tokens: int = Field(default=16, ge=1, le=256)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)

class CancelOnDisconnect(StoppingCriteria):
    def __init__(self, event): self.event=event
    def __call__(self, input_ids, scores, **kwargs): return self.event.is_set()

def create_app(model_path: str, adapter: str | None, device: str, chat_template: bool=False):
    cancel_on_disconnect=os.getenv("LLM_SERVE_CANCEL_ON_DISCONNECT","0")=="1"
    tokenizer=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(model_path,local_files_only=True)
    if adapter:
        from peft import PeftModel
        model=PeftModel.from_pretrained(model,adapter,local_files_only=True)
    model.to(device).eval(); lock=threading.Lock(); app=FastAPI(title="Deploy + Fine-tune Tutorial")
    @app.get("/health")
    def health(): return {"status":"ready","model":model_path,"adapter":adapter,"device":str(next(model.parameters()).device),"cancel_on_disconnect":cancel_on_disconnect,"chat_template":chat_template}
    @app.post("/generate")
    def generate(req: GenerateRequest):
        with lock:
            prompt=tokenizer.apply_chat_template([{"role":"user","content":req.text}],tokenize=False,add_generation_prompt=True) if chat_template else req.text
            inputs=tokenizer(prompt,return_tensors="pt").to(device); start=time.perf_counter()
            with torch.no_grad(): ids=model.generate(**inputs,max_new_tokens=req.max_new_tokens,do_sample=req.temperature>0,temperature=req.temperature if req.temperature>0 else None)
            text=tokenizer.decode(ids[0,inputs["input_ids"].shape[1]:],skip_special_tokens=True)
        return {"text":text,"latency_ms":round((time.perf_counter()-start)*1000,2)}
    @app.post("/generate/stream")
    async def stream(req: GenerateRequest, request: Request):
        prompt=tokenizer.apply_chat_template([{"role":"user","content":req.text}],tokenize=False,add_generation_prompt=True) if chat_template else req.text
        inputs=tokenizer(prompt,return_tensors="pt").to(device); streamer=TextIteratorStreamer(tokenizer,skip_prompt=True,skip_special_tokens=True)
        cancel_event=threading.Event()
        def run():
            kwargs={"stopping_criteria":StoppingCriteriaList([CancelOnDisconnect(cancel_event)])} if cancel_on_disconnect else {}
            with lock, torch.no_grad(): model.generate(**inputs,max_new_tokens=req.max_new_tokens,do_sample=req.temperature>0,temperature=req.temperature if req.temperature>0 else None,streamer=streamer,**kwargs)
        threading.Thread(target=run,daemon=True).start()
        if not cancel_on_disconnect:
            def events():
                for text in streamer: yield "data: "+json.dumps({"text":text},ensure_ascii=False)+"\n\n"
                yield "data: [DONE]\n\n"
            return StreamingResponse(events(),media_type="text/event-stream")
        async def cancellable_events():
            iterator=iter(streamer)
            try:
                while True:
                    text=await anyio.to_thread.run_sync(lambda: next(iterator,None),abandon_on_cancel=True)
                    if text is None: break
                    if await request.is_disconnected(): cancel_event.set(); break
                    yield "data: "+json.dumps({"text":text},ensure_ascii=False)+"\n\n"
                yield "data: [DONE]\n\n"
            finally:
                cancel_event.set()
        return StreamingResponse(cancellable_events(),media_type="text/event-stream")
    return app

def main():
    p=argparse.ArgumentParser(); p.add_argument("--model",default=".runtime/models/tiny-llama")
    p.add_argument("--adapter"); p.add_argument("--device",default="cpu"); p.add_argument("--port",type=int,default=8010); p.add_argument("--chat-template",action="store_true")
    args=p.parse_args()
    if args.port<1024 or args.port>65535: raise SystemExit("Use an unprivileged port 1024-65535")
    import uvicorn
    uvicorn.run(create_app(args.model,args.adapter,args.device,args.chat_template),host="127.0.0.1",port=args.port)
if __name__=="__main__": main()

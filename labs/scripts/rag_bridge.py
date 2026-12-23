"""Bridge the tutorial model server to the existing qwen3-rag-lab retrieval functions.
Hash mode is an offline wiring test only; ollama mode uses the repository's real embedding client.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, os, sys, urllib.request
from pathlib import Path
ROOT=Path(os.environ.get("RAG_REPO_ROOT",Path(__file__).resolve().parents[2]/"extensions"/"rag"))
PROJECT_ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

def load_rag():
    spec=importlib.util.spec_from_file_location("existing_rag",ROOT/"rag.py"); module=importlib.util.module_from_spec(spec); sys.modules[spec.name]=module; spec.loader.exec_module(module); return module

def hash_embed(texts):
    result=[]
    for text in texts:
        vec=[0.0]*128
        for token in text.lower().split(): vec[int(hashlib.sha256(token.encode()).hexdigest(),16)%128]+=1.0
        result.append(vec)
    return result

def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest="command",required=True)
    prep=sub.add_parser("prepare-index"); prep.add_argument("--mode",choices=["hash","semantic","ollama"],default="hash")
    prep.add_argument("--ollama-url",default="http://127.0.0.1:11434"); prep.add_argument("--embedding-model",default="qwen3-embedding:0.6b")
    ask=sub.add_parser("ask"); ask.add_argument("--query",required=True); ask.add_argument("--server",default="http://127.0.0.1:8010")
    ask.add_argument("--mode",choices=["hash","semantic","ollama"],default="hash"); ask.add_argument("--ollama-url",default="http://127.0.0.1:11434")
    ask.add_argument("--embedding-model",default="qwen3-embedding:0.6b"); ask.add_argument("--max-new-tokens",type=int,default=16)
    args=p.parse_args(); rag=load_rag(); mode="ollama" if args.mode=="semantic" else args.mode
    info={"name":"hash-smoke-v1","digest":"offline-hash-v1"}
    if mode=="ollama":
        from ollama_client import OllamaClient
        client=OllamaClient(args.ollama_url); matches=[m for m in client.list_models() if m.name==args.embedding_model]
        if not matches: raise SystemExit(f"Embedding model not found: {args.embedding_model}")
        info={"name":args.embedding_model,"digest":matches[0].digest}
    index_path=PROJECT_ROOT/".runtime/rag-index/index.json" if mode=="hash" else PROJECT_ROOT/".runtime/rag-index-semantic.json"
    if args.command=="prepare-index":
        if mode=="ollama":
            from ollama_client import OllamaClient
            client=OllamaClient(args.ollama_url)
            def embed(texts): return client.embed(args.embedding_model,texts)
        else: embed=hash_embed
        summary=rag.build_index(ROOT/"demo/knowledge_base/corpus.json",ROOT/"demo/knowledge_base/raw",index_path,embed,info)
        print(json.dumps(summary.__dict__,ensure_ascii=False,indent=2)); return
    index=rag.load_index(ROOT/"demo/knowledge_base/corpus.json",ROOT/"demo/knowledge_base/raw",index_path,info)
    if mode=="ollama":
        from ollama_client import OllamaClient
        vector=OllamaClient(args.ollama_url).embed(args.embedding_model,[rag.QUERY_PREFIX+args.query])[0]
    else: vector=hash_embed([rag.QUERY_PREFIX+args.query])[0]
    topics=rag.rank_topics(vector,index,k=2); items=rag.rank_items(vector,index,[t.id for t in topics if t.selected])
    selection=rag.select_memory(items,k=3,min_score=-1.0,context_budget=1000)
    prompt=("You are a RAG assistant. Use only the context.\nContext:\n"+selection.context+"\nQuestion: "+args.query+"\nAnswer:")
    payload=json.dumps({"text":prompt,"max_new_tokens":args.max_new_tokens}).encode()
    request=urllib.request.Request(args.server.rstrip("/")+"/generate",data=payload,headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(request,timeout=120) as response: answer=json.load(response)
    print(json.dumps({"selected_ids":selection.selected_ids,"context":selection.context,"answer":answer,"embedding_mode":args.mode},ensure_ascii=False,indent=2))
if __name__=="__main__": main()

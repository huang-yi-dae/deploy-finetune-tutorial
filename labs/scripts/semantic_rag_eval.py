"""Evaluate semantic retrieval against the parent public demo corpus using local Ollama embeddings."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]/"extensions"/"rag";sys.path.insert(0,str(ROOT))
PROJECT_ROOT=Path(__file__).resolve().parents[1]
from ollama_client import OllamaClient
from rag_bridge import load_rag

def main():
    p=argparse.ArgumentParser();p.add_argument("--model",default="qwen3-embedding:0.6b");p.add_argument("--out",default=".runs/semantic-rag-eval.json");args=p.parse_args()
    rag=load_rag();client=OllamaClient("http://127.0.0.1:11434");matches=[m for m in client.list_models() if m.name==args.model]
    if not matches:raise SystemExit(f"Missing embedding model: {args.model}")
    info={"name":args.model,"digest":matches[0].digest};index_path=PROJECT_ROOT/".runtime/rag-index-semantic.json"
    index=rag.load_index(ROOT/"demo/knowledge_base/corpus.json",ROOT/"demo/knowledge_base/raw",index_path,info)
    records=[]
    for item_id,item in index.active_items.items():
        query=f"请查询{item['title']}的相关信息。";vector=client.embed(args.model,[rag.QUERY_PREFIX+query])[0]
        topics=rag.rank_topics(vector,index,k=2);items=rag.rank_items(vector,index,[t.id for t in topics if t.selected]);selection=rag.select_memory(items,k=3,min_score=-1.0,context_budget=1000)
        rank=next((i+1 for i,x in enumerate(items) if x.id==item_id),None);hit=item_id in selection.selected_ids
        records.append({"source_id":item_id,"query":query,"selected_ids":selection.selected_ids,"rank":rank,"hit_at_3":hit})
    result={"status":"passed","embedding_model":args.model,"embedding_digest":matches[0].digest,"samples":len(records),
            "recall_at_3":sum(r["hit_at_3"] for r in records)/len(records),"mrr":sum((1/r["rank"]) if r["rank"] else 0 for r in records)/len(records),"records":records,
            "note":"查询由公开语料标题生成，只验证这13个演示条目的检索召回，不代表通用语义检索基准。"}
    out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="records"},ensure_ascii=False,indent=2))
if __name__=="__main__":main()

"""Build a deterministic SFT dataset from the parent repository's public demo corpus only."""
import hashlib, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]

def main():
    source=ROOT/"extensions/rag/demo/knowledge_base/corpus.json"; corpus=json.loads(source.read_text(encoding="utf-8"))
    items=[x for x in corpus["items"] if x["active"]]
    train=[]; valid=[]
    for i,item in enumerate(items):
        row={"prompt":f"上下文：{item['title']}。{item['text']}\n问题：请说明{item['title']}。","response":item["text"],"source_id":item["id"]}
        (valid if i%4==0 else train).append(row)
    for name,rows in [("rag_sft_train.jsonl",train),("rag_sft_valid.jsonl",valid)]:
        path=ROOT/"labs/data"/name
        path.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows),encoding="utf-8")
    manifest={"source":"extensions/rag/demo/knowledge_base/corpus.json","source_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
              "train_count":len(train),"valid_count":len(valid),"split":"active items; index % 4 == 0 to validation",
              "note":"只使用 extensions/rag/demo 的公开演示语料，没有另造事实数据。"}
    (ROOT/"labs/data/rag_sft_manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(manifest,ensure_ascii=False,indent=2))
if __name__=="__main__": main()

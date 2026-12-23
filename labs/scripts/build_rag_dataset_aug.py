"""Augment prompt forms from the parent public demo corpus; split by item to prevent leakage."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
TEMPLATES=[
 ("上下文：{title}。{text}\n问题：请说明{title}。"),
 ("记忆问答。已知：{text}。问：{title}是什么？请只回答已知事实。"),
 ("请根据以下个人记忆简洁作答。记忆：{title}：{text}。问题：{title}。")
]
def main():
    source=ROOT/"extensions/rag/demo/knowledge_base/corpus.json"; corpus=json.loads(source.read_text(encoding="utf-8")); items=[x for x in corpus["items"] if x["active"]]
    train=[];valid=[]
    for i,item in enumerate(items):
        target=valid if i%4==0 else train
        for j,t in enumerate(TEMPLATES if target is train else TEMPLATES[:2]):
            target.append({"prompt":t.format(title=item["title"],text=item["text"]),"response":item["text"],"source_id":item["id"],"variant":j+1})
    for name,rows in [("rag_aug_train.jsonl",train),("rag_aug_valid.jsonl",valid)]:
        (ROOT/"labs/data"/name).write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows),encoding="utf-8")
    train_ids={r["source_id"] for r in train}; valid_ids={r["source_id"] for r in valid}
    assert not train_ids&valid_ids
    manifest={"source_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),"train_count":len(train),"valid_count":len(valid),
              "train_items":len(train_ids),"valid_items":len(valid_ids),"split":"active item index % 4 == 0 to validation; all variants stay with item",
              "note":"仅改变问法，事实与答案全部来自 extensions/rag/demo 的公开演示语料；验证条目不参与训练。"}
    (ROOT/"labs/data/rag_aug_manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8");print(json.dumps(manifest,ensure_ascii=False,indent=2))
if __name__=="__main__":main()

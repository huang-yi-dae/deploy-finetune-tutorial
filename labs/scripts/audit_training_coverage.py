"""Replay the deterministic training sampler and report which generated rows/items were actually used."""
import argparse,json
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser();p.add_argument("--config",default="configs/train_qwen_lora_24steps.json");p.add_argument("--out",default=".runtime/output/qwen25-0.5b-lora-24/train_coverage.json");args=p.parse_args()
    cfg=json.loads(Path(args.config).read_text(encoding="utf-8"));rows=[json.loads(x) for x in Path(cfg["train_data"]).read_text(encoding="utf-8").splitlines() if x.strip()]
    used=[rows[i%len(rows)] for i in range(cfg["max_steps"])];counts=Counter(r["source_id"] for r in used);all_ids={r["source_id"] for r in rows}
    result={"config":args.config,"generated_rows":len(rows),"generated_items":len(all_ids),"steps":cfg["max_steps"],"actually_used_rows":len(used),
            "actually_used_items":len(counts),"used_item_counts":dict(counts),"unused_items":sorted(all_ids-set(counts)),
            "note":"每步顺序取1条；used_rows 是实际参与训练的样本数，不等于生成行数。"}
    out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8");print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=="__main__":main()

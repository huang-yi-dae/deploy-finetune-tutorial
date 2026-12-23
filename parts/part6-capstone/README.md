# Part 6 · 综合项目

把前面所有零件装成一台能用的机器：取一份公开演示语料 → 微调一个 0.5B 模型 → 评估 → 合并 → 起服务 → 接进本仓库自带的 RAG 服务与前端界面，最后做一次归因分析。

## 章节

| 章 | 学什么 | 实验 |
|---|---|---|
| [ch20 接回 RAG](./ch20-rag-integration.md) | hash/语义两种检索、上下文注入、端到端问答 | `rag_bridge.py` + `semantic_rag_eval.py` |
| [ch21 综合验收](./ch21-capstone.md) | 全链路闭环 + 上下文消融归因 | `context_ablation.py` + `audit_training_coverage.py` |

## 学完能做到

- 把 `labs/` 里微调出的模型接到 `extensions/rag/` 的检索器上，让答案引用真实检索到的上下文。
- 区分「模型答对了」到底是检索给了上下文，还是模型真记得。
- 做一次无上下文/有上下文的对照，并用它推翻一个想当然的归因。

## 超模结构

```text
labs/scripts/rag_bridge.py  ──只读导入──>  extensions/rag/rag.py
        │                                        │
        └── 起服务 / 提问 ── HTTP ──> labs/scripts/serve.py
```

`rag_bridge.py` 不复制检索代码，而是直接导入扩展模块的 `rag.py`；两个模块的分工是：`labs/` 负责实验与模型，`extensions/rag/` 负责检索与前端。

## 先修

Part 3（合并与回灌）与 Part 1 ch04（并发）。需要本机 Ollama 与 `qwen3-embedding:0.6b` 才能做语义检索。

## 验证边界

hash 模式检索、上下文注入、上下文消融、语义检索评测、前端浏览器渲染与交互**本机已验证**（2026-12-23 重跑）；仍**未验证**的是 GPU/QLoRA，以及把 adapter 直接接进前端（需 GGUF 烘焙 + `ollama create`）。

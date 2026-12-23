# Part 3 · 微调实战

把 Part 2 的原理落到一个真实模型上：数据怎么准备、训练完怎么证明它真的变好了、权重怎么合并、怎么接回服务。

## 章节

| 章 | 学什么 | 实验 |
|---|---|---|
| [ch12 SFT 数据](./ch12-sft-data.md) | prompt/response schema、去重、train/valid 泄漏检查 | `data_lab.py` |
| [ch13 评估](./ch13-evaluation.md) | exact match、字符 F1、留出集、与基座对照 | `eval_chat.py` |
| [ch14 合并与导出](./ch14-merge-and-export.md) | 合并 LoRA、独立加载验证、GGUF 烘焍（未验证） | `merge_lora.py` |
| [ch15 回灌服务](./ch15-serving-handoff.md) | merged + chat template、如何确认服务真的在用新权重 | `serve.py --chat-template` |

## 学完能做到

- 把一份对话数据整理成可训练、无泄漏、可审计的 SFT 集。
- 用留出集 metrics 而不是 loss 来判断微调是否有效，并说清这两个指标的边界。
- 合并 adapter 到基座，验证合并后的模型能独立加载。
- 把新权重接回服务，并用「同一问题对比基座/微调输出」证明自己真的换上了。

## 先修

Part 2。需要知道什么是过拟合、什么是留出集。

## 本章组最重要的一个教训

留出集上 EM 从 0/8 到 3/8、F1 从 0.3012 到 0.6476，看上去很好看。但这些输入都带着目标上下文，所以它只说明「给定上下文时的复述变好了」，**不能得出「模型学到了知识」**。ch13 与 ch21 会把这件事拆开讲透。

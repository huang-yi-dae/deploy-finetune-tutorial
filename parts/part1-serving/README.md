# Part 1 · 推理部署入门

从「模型吐出一个 token」到「一个能接收并发请求的 HTTP 服务」。这一 Part 是全教程的基石：后面微调完要回灌服务、要压测、要算显存，靠的都是这里建立的手感。

## 章节

| 章 | 学什么 | 实验 |
|---|---|---|
| [ch01 推理基础](./ch01-inference-basics.md) | 张量、logits、一次完整前向 | `model_lab.py prepare/inspect/generate` |
| [ch02 生成与基准](./ch02-generation-and-benchmark.md) | 贪心 vs 采样、确定性、如何测耗时 | `model_lab.py benchmark` |
| [ch03 HTTP 服务](./ch03-http-service.md) | FastAPI 契约、`/health` 与 `/generate` | `serve.py` + `Invoke-RestMethod` |
| [ch04 流式与并发](./ch04-streaming-and-concurrency.md) | SSE、全局锁、背压、断连取消 | `serve.py` + `pressure_lab.py` |
| [ch05 显存预算](./ch05-memory-budget.md) | 权重/KV/激活分开算、无 GPU 降级 | `memory_budget.py` |
| [ch06 量化入门](./ch06-quantization.md) | CPU int8 动态量化的误差与代价 | `quant_lab.py` |

## 学完能做到

- 说清 logits 的形状为什么是 `[batch, seq, vocab]`，并手算一个模型的参数量。
- 把模型包成服务，用两条 PowerShell 命令完成验收。
- 看出「16/16 成功」背后的排队：全局锁下 P95 为什么会飙。
- 给定参数量、精度与序列长度，估算显存是否够。

## 先修

Part 0。需要一点 Python 类和 HTTP 常识。

## 建议节奏

ch01–ch02 一天，ch03–ch04 两天，ch05–ch06 一天。所有实验都是 CPU 可跑，不需要 GPU。

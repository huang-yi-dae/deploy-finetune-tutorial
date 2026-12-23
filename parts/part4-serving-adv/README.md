# Part 4 · 部署进阶

前面的服务是拿来教学用的。这一 Part 面对真实选型：什么场景该用什么框架、并发上来后吞吐与延迟怎么取舍、量化部署到底省了什么。

## 章节

| 章 | 学什么 | 实验 |
|---|---|---|
| [ch16 Serving 框架选型](./ch16-serving-frameworks.md) | llama.cpp/Ollama、vLLM、SGLang、TGI 的分工与取舍 | 无（全章**未验证**） |
| [ch17 压测与显存](./ch17-pressure-and-memory.md) | 吞吐/延迟/显存三角、P50/P95、KV 随并发增长 | `pressure_lab.py` + `memory_budget.py` |
| [ch18 量化部署](./ch18-quantized-deployment.md) | int8 动态量化到 GPU 4bit/8bit 权重、精度验收 | `quant_lab.py` |

## 学完能做到

- 按「单卡 24GB」「无 GPU」「要 OpenAI 兼容 API」三种场景选出框架，并说清为什么不选另一种。
- 读懂一份压测报告：到底是延迟高，还是吞吐低，还是显存不够。
- 把估算与实测对上，而不是拿一个数字到处套。
- 说清量化在权重、带宽、算力三处的不同收益。

## 先修

Part 1（服务与压测）、Part 2（模型结构）、Part 3（合并产物）。

## 验证边界

ch16 全章**未验证**：本机无 CUDA，没有在 GPU 上装过 vLLM/SGLang/TGI。ch17 的功能面本机已验证（16/16、SSE 4/4、取消开关），但容量结论不适用生产。ch18 的 CPU int8 已验证，GPU 4bit 部分**未验证**。

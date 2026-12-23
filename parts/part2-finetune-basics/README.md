# Part 2 · 微调原理与最小实现

这一 Part 回答两个问题：模型里面到底长什么样？微调到底改了什么？然后在一个 87K 参数的微型模型上，亲手把训练循环跑一遍。

## 章节

| 章 | 学什么 | 实验 |
|---|---|---|
| [ch07 模型结构](./ch07-model-structure.md) | config 如何决定参数量、显存预算的起点 | `model_lab.py prepare/inspect` |
| [ch08 LoRA](./ch08-lora.md) | 低秩增量 A·B、rank/alpha、可训练参数占比 | `train_lora.py` + 真实 Qwen 训练 |
| [ch09 QLoRA](./ch09-qlora.md) | 4bit 量化基座 + LoRA、NF4 与双量化 | `qlora_preflight.py`（结构验证） |
| [ch10 训练循环](./ch10-training-loop.md) | 交叉熵、teacher forcing、梯度累积、顺序采样 | `train_lora.py` |
| [ch11 GPU 门槛](./ch11-gpu-preflight.md) | CUDA/驱动/显存/bitsandbytes 就绪检查 | `gpu_lab.py` + `environment_probe.py` |

## 学完能做到

- 看着 config 手算出 embedding / attention / MLP 各占多少参数，并与 inspect 报告对上。
- 解释 LoRA 为什么能在只训 2,048 个参数的情况下改变模型行为。
- 说清 QLoRA 省的是哪部分显存，以及为什么它不能顺手把 KV cache 也降到 4bit。
- 自己写一遍带梯度累积的训练循环，并看懂 loss 曲线为什么不能直接当质量指标。

## 先修

Part 1（尤其是 ch01 与 ch05）。需要知道什么是梯度、什么是交叉熵。

## 验证边界

ch08 与 ch10 的微型模型路径**本机已验证**；ch09 与 ch11 是**结构验证**：本机 CUDA 不可用、未安装 bitsandbytes，4bit 训练与 GPU 推理都没有真跑。要升级这两章，得上云或换一台有可用 CUDA 的机器，并提交 `peak_allocated_bytes` 报告。

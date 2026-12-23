# 第 05 章自测题：显存预算

> 验证边界：**本机已验证**memory_budget.py 的教学近似估算；**未验证**GPU 峰值显存实测。所有估算值只能用于排错，不能承诺不会 OOM。

## 自测题 1：推理与训练的显存预算包含哪些主要项？

**参考答案**：推理至少要考虑权重、KV cache、激活或临时 workspace；LoRA 训练还要考虑梯度和优化器状态。本项目脚本输出 weights、kv、activation、workspace、lora_optimizer 与 total。KV cache 随层数、KV 头数、头维度、序列长度和 batch 变化。

**评分点**：
- 列出权重与 KV cache（2 分）。
- 列出激活、workspace、LoRA 优化器状态（2 分）。
- 说明序列长度和 batch 的影响（1 分）。

## 自测题 2：为什么加入 LoRA 后 headroom 会下降？

**参考答案**：LoRA 冻结基座大部分权重，但可训练参数仍需梯度与优化器状态，因此会增加显存。脚本按可训练参数约 20 字节估算 lora_optimizer；加入 LoRA 后 total 上升，headroom_gib = vram - total 随之下降。传入的 lora-trainable 应是适配器可训练参数量，而不是模型总参数量。

**评分点**：
- 解释梯度/优化器状态开销（2 分）。
- 说明 total 上升导致 headroom 下降（2 分）。
- 区分可训练参数与总参数（1 分）。

## 自测题 3：为什么显存估算只是教学近似？

**参考答案**：脚本固定加入 2 GiB workspace，activations 使用 12 × layers × seq × batch × hidden_size × activation_bytes 的教学近似，并不对应某个具体框架的实测激活值。权重、KV 与激活精度必须分开：4bit 权重不表示 KV/激活也是 4bit。真实占用还受算子实现、碎片、批处理、检查点和框架版本影响，不能替代 torch.cuda.max_memory_allocated 等峰值测量。

**评分点**：
- 指出 activation 公式是近似（3 分）。
- 指出 workspace 为固定近似（1 分）。
- 提出真实 GPU 峰值测量（1 分）。

## 自测题 4：能否把 24GB 配置直接套用到 8GB 显卡？

**参考答案**：不能。24GB 配置可能包含特定模型、序列长度、batch 和训练设置；8GB 显卡需要重新估算并实测，还要考虑系统显示占用。正确做法是先用脚本做保守估算，再在目标 GPU 上逐步降低序列长度或 batch，并记录峰值显存。当前本机没有 CUDA torch，不能宣称该配置在 8GB 卡上可运行。

**评分点**：
- 明确不能直接套用（2 分）。
- 提出重新估算、降载和实测（2 分）。
- 保持 GPU 状态未验证（1 分）。

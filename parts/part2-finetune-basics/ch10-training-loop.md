# 第 10 章 Loss 与训练循环：四步到底更新了什么

> **本机已验证**。四步 CPU LoRA 训练已实际运行，loss 与参数量为实测值；通用任务效果、收敛性和断点续训未验证。

第 9 章确认了数据格式，但模型不会因为读取文件而自动学会作答。训练循环需要依次完成前向计算、反向传播、梯度裁剪与优化器更新；loss 是衡量预测与目标之间差距的数值，优化器根据梯度调整参数。

本章只运行四步 CPU LoRA 训练，观察哪些参数被更新、报告如何生成，以及产物能否支持断点续训。

## 1. 本章目标

本章结束后，你应能做到：

- 理解交叉熵 loss、teacher forcing、梯度累积与顺序采样器的作用。
- 能运行 CPU LoRA SFT 并读取 train_report.json。
- 区分 loss 下降与语言质量提升。
- 解释为什么随机初始化模型的 loss 变化只验证计算链路。

## 2. 原理讲解

### 2.1 交叉熵与 teacher forcing

交叉熵（cross-entropy）衡量模型预测分布与目标分布之间的差距。在语言模型中，目标分布是 one-hot：真实 token 概率为 1，其余为 0。模型对每个位置输出词表大小的 logits，经 softmax 后与目标计算交叉熵 loss。

Teacher forcing 指训练时将真实答案作为下一步输入，而非用模型自身的预测。这加速收敛，但推理时模型需要面对自己的预测误差累积。本章的 labels 构造即采用 teacher forcing。

### 2.2 Prompt mask 与 response loss

train_lora.py 读取 prompt 与 response，分别 tokenize 后拼接。input_ids 是完整序列；labels 只对 response 位置计算 loss，prompt 位置设为 -100（PyTorch 的忽略标记）。这样模型不会因复述输入而产生梯度。

### 2.3 反向传播、梯度裁剪与 AdamW

反向传播根据 loss 计算各参数的梯度；梯度裁剪限制梯度范数（本章为 1.0），避免单步更新过大导致训练不稳定；AdamW 是本章使用的优化器，仅接收 `requires_grad=True` 的参数。

### 2.4 梯度累积与顺序采样器

梯度累积允许在显存有限时模拟更大 batch：多次前向后向后再执行一次优化器步骤。本章 batch size 为 1、不累积，仅为演示。

顺序采样器按固定顺序遍历数据，便于复现。真实训练通常打乱顺序以减少过拟合。

### 2.5 关键超参

- `max_steps=4`：只验证链路，不足以收敛。
- `learning_rate=0.0005`：教学起点，非通用最优值。
- `rank=4`、`alpha=8`、`dropout=0.05`：LoRA 容量与正则化设置。
- `max_length=32`：超长序列会被截断；labels 同步截断。
- 优化器：AdamW，仅接收 LoRA 参数。

## 3. 动手实验

从仓库根目录进入 labs 后运行：

~~~powershell
cd labs
..\.venv\Scripts\python.exe scripts\train_lora.py --config configs\train_lora_cpu.json
Get-Content -Raw -Encoding UTF8 .runtime\output\lora-cpu\train_report.json
~~~

如果 `.runtime/output/lora-cpu` 已存在，脚本会拒绝覆盖；这是保护产物的设计。此时应读取既有报告，不要在未确认内容前删除目录。

### 本机实测结果

四步训练 loss 变化：

| Step | Loss      |
|------|-----------|
| 1    | 3.690168  |
| 2    | 3.706749  |
| 3    | 3.689913  |
| 4    | 3.609772  |

- 总耗时：**0.226s**
- trainable_parameters：**2,048**
- all_parameters：**89,408**
- backend：**cpu**

### 关键结论

**Loss 下降不等于模型变强。** 本章使用随机初始化的微型模型，四步训练只验证计算链路是否正确连通，不足以让模型学会任何有意义的语言能力。真实的 SFT 需要预训练基座、充足数据与数千步以上的训练。

## 4. 预期输出

运行成功后，`.runtime/output/lora-cpu/` 目录包含：

- `adapter_config.json`：LoRA 配置
- `adapter_model.safetensors`：LoRA 权重
- `tokenizer.json`、`tokenizer_config.json`、`special_tokens_map.json`：tokenizer 文件
- `train_report.json`：训练报告

`train_report.json` 示例关键字段：

~~~json
{
  "status": "passed",
  "steps": 4,
  "losses": [3.690168, 3.706749, 3.689913, 3.609772],
  "trainable_parameters": 2048,
  "all_parameters": 89408,
  "backend": "cpu",
  "elapsed_seconds": 0.226
}
~~~

## 5. 验收标准与常见坑

### 验收标准

- [ ] 新输出目录中生成 adapter 配置、权重、tokenizer 文件与 train_report.json。
- [ ] 报告 `status=passed`、`steps=4`、`backend=cpu`。
- [ ] loss 按 step 记录，实测终点为 **3.609772**。
- [ ] trainable 参数为 **2,048**，总参数为 **89,408**。
- [ ] 能解释四步 loss 下降不代表模型学会可靠问答。
- [ ] 理解本章产物不支持断点续训（未保存优化器状态）。

### 常见坑

| 症状 | 原因 | 解法 |
|------|------|------|
| 重复运行报错 | 输出目录已存在，脚本拒绝覆盖 | 读取既有报告，或确认后删除目录 |
| loss 为 NaN | 学习率过大或数据异常 | 降低 learning_rate，检查数据格式 |
| 只比较首尾 loss | 忽略中间波动和是否有限 | 检查每步 loss 是否均为有限值 |
| 期待 4 步产生可用模型 | 步数远不足以收敛 | 真实训练需预训练基座 + 充足数据 |
| 把 prompt token 计入 loss | labels 构造错误 | 确认 prompt 位置 labels=-100 |

### 验证状态重申

**本机已验证**：四步 CPU 训练已运行，loss 与参数量如上。通用任务效果、收敛性和断点续训**未验证**。演示任务上的 24 步效果对照见后续章节。

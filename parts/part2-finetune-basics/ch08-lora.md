# 第 08 章 LoRA 到底在改什么——低秩增量的参数高效微调

> **本机已验证**。微型模型 CPU 4 步训练、真实 Qwen2.5-0.5B 24 步训练均已运行。

第 07 章我们拆解了模型的参数来源，看到 embedding、attention、MLP、lm_head 各占多少。本章引入 LoRA——一种只训练少量参数就能改变模型行为的技术。核心问题是：LoRA 到底在改什么？为什么能省显存？

## 1. 本章目标

本章结束后，你应能做到：

- 理解低秩增量矩阵 A·B 如何减少可训练参数。
- 会配置 rank、alpha、dropout 与 target_modules。
- 能解读训练报告中 trainable / all 参数占比。
- 在微型模型和真实小模型上完成 LoRA 训练。

## 2. 原理讲解

### 2.1 低秩增量

LoRA（Low-Rank Adaptation）的核心思想是：冻结基座权重 W，只在旁边加一个低秩增量 ΔW = A·B。

假设 W 是 `d × d` 的方阵，直接训练 W 需要 d² 个参数。LoRA 引入两个小矩阵：

- A：`d × r`，随机初始化。
- B：`r × d`，初始化为零。

前向计算时，输出变成 `W·x + A·B·x`。由于 B 初始为零，训练开始时增量部分不起作用，不会破坏基座模型的行为。

参数量从 d² 降到 `2 × d × r`。当 r << d 时，参数量大幅减少。这就是 LoRA 「参数高效」的原因。

### 2.2 rank、alpha、dropout、target_modules

- **rank (r)**：低秩矩阵的秩。越大容量越强，但参数也越多。常用 4、8、16、32。
- **alpha**：缩放因子。实际增量缩放为 `alpha / rank × A·B`。alpha=rank 时不缩放。
- **dropout**：训练时随机丢弃部分输出，防止过拟合。常用 0.05–0.1。
- **target_modules**：指定哪些层加入 LoRA。常用 `q_proj`、`v_proj`（只改注意力），也可扩展到全部线性层。

### 2.3 为什么省显存

LoRA 冻结基座权重，只有 A 和 B 需要梯度和优化器状态。以微型模型为例：

- 总参数：89,408（含 LoRA 增量后）
- 可训练参数：2,048（仅 LoRA 部分）
- 占比：`2,048 / 89,408 ≈ 2.29%`

梯度只需存 2,048 个参数的，优化器状态（如 Adam 的动量）也只存这部分。显存节省主要来自优化器状态的减少，而非权重本身。

## 3. 动手实验

### 3.1 微型模型 CPU 训练

打开 PowerShell，从仓库根目录进入 labs：

```powershell
cd labs
..\.venv\Scripts\python.exe scripts\train_lora.py --config configs\train_lora_cpu.json
```

预期输出类似：

```
trainable: 2,048 / all: 89,408
step 1 loss: 3.690168
step 2 loss: 3.706749
step 3 loss: 3.689913
step 4 loss: 3.609772
elapsed: 0.226s
```

4 步 loss 有波动，不能据此宣称收敛。

### 3.2 真实 Qwen2.5-0.5B 训练

确保已下载 Qwen2.5-0.5B-Instruct 到 `.runtime/models/`，并准备好增强数据集：

```powershell
cd labs
..\.venv\Scripts\python.exe scripts\train_chat_lora.py --config configs\train_qwen_lora_24steps.json
```

预期输出：

```
trainable: 540,672 / all: 494,573,440
step 1 loss: 0.880800
...
step 10 loss: 0.925232
step 11 loss: 0.045476
...
step 24 loss: 0.101392
elapsed: 204.104s
```

增强集生成 27 条样本（来自 9 个训练条目，每条 3 种问法），但 24 步顺序采样每步只取 1 条，实际覆盖 24 条 / 8 条目。preferences-2 的 3 条样本未参与训练。

运行覆盖审计核对：

```powershell
cd labs
..\.venv\Scripts\python.exe scripts\audit_training_coverage.py --config configs\train_qwen_lora_24steps.json
```

### 3.3 加载 adapter 验证

```powershell
cd labs
..\.venv\Scripts\python.exe scripts\model_lab.py inspect --model .runtime\models\tiny-llama --adapter .runtime\output\lora-cpu
```

adapter 必须与 base model 一起加载；单独保存的 adapter 不能脱离基座部署。

## 4. 预期输出

- 微型模型：trainable 2,048 / all 89,408，loss 从 3.690168 波动到 3.609772，耗时 0.226s。
- 真实 Qwen：trainable 540,672 / all 494,573,440，loss 从 0.880800 降到 0.101392（有波动），耗时 204.104s。
- 覆盖审计报告实际使用 24 条 / 8 条目，preferences-2 的 3 条未参与。

## 5. 验收标准与常见坑

验收标准：

- [ ] 微型模型训练报告 trainable 2,048 / all 89,408。
- [ ] 真实 Qwen 训练报告 trainable 540,672 / all 494,573,440。
- [ ] 能解释 LoRA 为何省显存（梯度与优化器状态只存 LoRA 部分）。
- [ ] 能说明 rank、alpha、dropout 的作用。
- [ ] 使用 --adapter 能完成 inspect 与 generate。
- [ ] 不把参数量减少直接等同于效果更好。

常见坑：

- 把 adapter 当成完整模型单独加载。
- 认为 loss 下降等于模型「学会」了知识；可能只是记住了训练样本。
- 忽略顺序采样导致部分样本未参与训练。
- 用随机模型输出判断 LoRA 是否有效。

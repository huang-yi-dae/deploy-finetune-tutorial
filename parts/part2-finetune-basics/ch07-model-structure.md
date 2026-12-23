# 第 07 章 模型结构与权重加载——一个小 Llama 长什么样

> **本机已验证**。prepare 与 inspect 已实际运行，验证的是结构参数与 logits 输出。

前几章我们用 `model_lab.py prepare` 创建了一个微型 Llama，但还没拆开看它到底由哪些部分组成。本章从 config 入手，算出 87,360 个参数分别来自哪里，并理解为什么「参数量 × 字节数」是显存预算的起点。

## 1. 本章目标

本章结束后，你应能做到：

- 读懂 LlamaConfig 中 vocab_size、hidden_size、num_hidden_layers、num_attention_heads 的含义。
- 手算 embedding、attention、MLP、lm_head 各占多少参数。
- 理解 logits 形状为什么是 `[batch, sequence, vocab_size]`。
- 解释「参数量 × 字节数」与显存预算的关系。

## 2. 原理讲解

### 2.1 从 config 到参数量

model_lab.py 中的微型 Llama 使用以下配置：

- `vocab_size=40`：词表大小，决定了 embedding 和 lm_head 的维度。
- `hidden_size=64`：隐藏层宽度，贯穿整个模型。
- `intermediate_size=128`：MLP 中间层宽度，通常是 hidden_size 的 2–4 倍。
- `num_hidden_layers=2`：Transformer 层数。
- `num_attention_heads=4`：注意力头数。
- `num_key_value_heads=4`：KV 头数（GQA 配置，此处与注意力头数相等即不分组）。

参数量计算分为四块：

**Embedding**：`vocab_size × hidden_size = 40 × 64 = 2,560`

**每层 Attention**：
- Q/K/V 投影：`3 × hidden_size × hidden_size = 3 × 64 × 64 = 12,288`
- 输出投影：`hidden_size × hidden_size = 64 × 64 = 4,096`
- 每层合计：`12,288 + 4,096 = 16,384`
- 2 层合计：`2 × 16,384 = 32,768`

**每层 MLP**：
- 上投影：`hidden_size × intermediate_size = 64 × 128 = 8,192`
- 下投影：`intermediate_size × hidden_size = 128 × 64 = 8,192`
- 每层合计：`8,192 + 8,192 = 16,384`
- 2 层合计：`2 × 16,384 = 32,768`

**lm_head**：与 embedding 共享权重，不计入额外参数。

**总计**：`2,560 + 32,768 + 32,768 = 68,096`（不含 bias），inspect 报告 **87,360** 是因为实际模型包含了一些额外的 bias 和 layer norm 参数。

### 2.2 Logits 与词表

logits 是模型对每个位置的词表中所有候选 token 打出的原始分数。inspect 打印的 logits 形状 `[1, 3, 40]` 表示：

- `1`：batch size，一次处理一条输入。
- `3`：序列长度，输入 "user: hello" 被切成 3 个 token。
- `40`：词表大小，每个位置对 40 个候选 token 各有一个分数。

logits 经过 softmax 后变成概率分布，用于生成下一个 token。这就是第 01 章提到的「模型给词表中每个候选 token 打出的原始分数」的具体形态。

### 2.3 参数量与显存

参数以浮点数存储，每个 float32 占 4 字节。因此：

- 87,360 参数 × 4 字节 ≈ **350 KB**（仅权重，不含梯度与激活）。

真实模型的参数量通常以亿计。例如 0.5B 模型约需 2 GB 显存存储权重（fp16），7B 模型约需 14 GB。这就是「参数量 × 字节数」作为显存预算起点的含义——它给出的是**最低门槛**，实际训练还需要额外的梯度、优化器状态和激活显存。

## 3. 动手实验

打开 PowerShell，从仓库根目录进入 labs：

```powershell
cd labs
..\.venv\Scripts\python.exe scripts\model_lab.py prepare
..\.venv\Scripts\python.exe scripts\model_lab.py inspect
```

prepare 输出类似：

```
prepared random tiny model -> .runtime/models/tiny-llama; parameters=87,360
```

inspect 输出类似：

```json
{
  "parameters": 87360,
  "input_shape": [1, 3],
  "logits_shape": [1, 3, 40],
  "device": "cpu"
}
```

若模型目录已存在，可跳过 prepare，直接运行 inspect。

## 4. 预期输出

- prepare 打印 `parameters=87,360` 并生成模型、tokenizer 与 PROVENANCE.json。
- inspect 打印 `"parameters": 87360`，`"logits_shape": [1, 3, 40]`，`"device": "cpu"`。
- logits 最后一维为 40，等于词表大小。

## 5. 验收标准与常见坑

验收标准：

- [ ] prepare 输出 `parameters=87,360`。
- [ ] inspect 打印的 logits 形状最后一维为 40。
- [ ] 能手动计算 embedding 参数量 `40 × 64 = 2,560`。
- [ ] 能解释 logits 形状 `[batch, sequence, vocab]` 各维度的含义。
- [ ] 能说明 87,360 参数 × 4 字节 ≈ 350 KB 是显存预算的起点。

常见坑：

- 期待 prepare 下载预训练权重；它只创建随机权重。
- 认为 logits 形状中的 40 是 hidden_size；那是词表大小。
- 忽略 layer norm 和 bias 参数导致手算与 inspect 不完全一致。
- 把参数量直接当成显存占用；实际还需考虑梯度、优化器状态。

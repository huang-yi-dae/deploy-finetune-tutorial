# 第 01 章 推理基线：从随机权重到 logits

> **验证边界**：`prepare`、`inspect`、`generate` 三个子命令**本机已验证**（CPU、`torch 2.6.0+cpu`）；GPU 上的同名实验**未验证**。本章只验收计算链路，不验收模型效果。

环境固定以后（第 00 章），Part 1 要回答的是「把模型跑起来」到底包含哪些动作。最省事的做法是下载一个外语模型试一下，但那会把下载失败、权重版本、显存不足混成同一个报错，于是你无法判断问题出在哪一步。本章换一条路：**用固定随机种子造一个 87,360 参数的微型 Llama**，把下载因素完全移出实验。

一句话概括本章要证明的事：文本能被切成 token 编号，编号能走完一次前向得到 `[1, 3, 40]` 的 logits，再从 logits 里取出下一个 token。这条链路通了，后面换任何真实模型都只是换权重，不是换逻辑。它故意不会说人话——随机权重的输出本来就没有意义。

## 1. 本章目标

本章结束后，你应能做到：

- 运行 `scripts\model_lab.py prepare`，生成一个参数量恰好为 87,360 的离线微型模型，并确认 `.runtime\models\tiny-llama\PROVENANCE.json` 里 `pretrained` 为 `false`。
- 运行 `inspect`，读出 `input_shape` 为 `[1, 3]`、`logits_shape` 为 `[1, 3, 40]`，并解释这三个数字分别来自哪里。
- 把 87,360 个参数按 embedding / attention / MLP / norm / lm_head 拆成可手算的几项，加回原值。
- 运行 `generate --max-new-tokens 4`，得到 4 个新 token 的文本，并说明它为什么不通顺。
- 明确指出本章不依赖网络，也不构成任何「模型能力」结论。

## 2. 原理讲解

### 2.1 tokenizer：把文本变成编号

模型不读字符串，只读整数。**tokenizer** 就是这两者之间的转换器：它把文本切成 **token**（模型处理的最小单元），再把每个 token 映射成词表里的编号，得到 **input_ids**。

`model_lab.py prepare` 创建的是一个 `WordLevel` tokenizer，预处理用空格切分，并且内置了一份 40 个词的固定词表。所以 `user: hello` 会被切成三个 token：`user`、`:`、`hello`——恰好是 `inspect` 里 `input_shape` 的第二个数字 `3`。这不是巧合，而是本章最值得亲手验证的一次对齐：**序列长度由 tokenizer 决定，不由字符数决定**。

词表只有 40 个词，包含 `<pad>`、`<unk>`、`<eos>` 三个特殊 token 和 `server`、`量化`、`微调`、`部署` 这类词。`WordLevel` 遇到没登记的词会映射成 `<unk>`，所以它天然无法处理真实中文句子——这是为了把词表大小压到 40，使 `logits` 的最后一维看得见、算得清。

### 2.2 config：参数量为什么是 87,360

`prepare` 用的 `LlamaConfig` 是：`vocab_size=40`、`hidden_size=64`、`intermediate_size=128`、`num_hidden_layers=2`、`num_attention_heads=4`、`num_key_value_heads=4`、`max_position_embeddings=128`。

按块算一遍（这是验收项之一）：

- **embedding**：`40 × 64 = 2,560`
- **attention（每层）**：Q/K/V 三个投影 `3 × 64 × 64 = 12,288`，加输出投影 `64 × 64 = 4,096`，共 `16,384`；2 层为 `32,768`
- **MLP（每层）**：Llama 的 MLP 有**三个**矩阵——`gate_proj`、`up_proj`、`down_proj`，每个 `64 × 128 = 8,192`，合计 `24,576`；2 层为 `49,152`
- **RMSNorm**：每层 `input_layernorm` 与 `post_attention_layernorm` 各 `64`，加上最后的 `norm` `64`，共 `2 × 2 × 64 + 64 = 320`
- **lm_head**：`40 × 64 = 2,560`

相加：`2,560 + 32,768 + 49,152 + 320 + 2,560 = 87,360`，与 `inspect` 报的 `87360` 完全一致。许多手算会把 MLP 当成两个矩阵，于是少算 `16,384`——这是最常见的对不上原因，第 5 节把它列进了坑表。

### 2.3 一次前向：input_ids、attention_mask、logits

- **input_ids**：token 的编号序列，形状 `[batch, sequence]`，本例是 `[1, 3]`。
- **attention_mask**：与 `input_ids` 同形状的 0/1 掩码，标出哪些位置是真实 token、哪些是补齐位置。单条不含 padding 的输入全是 1。
- **logits**：模型对每个位置的**每一个**词表候选打出的原始分数（未归一化），形状 `[batch, sequence, vocab_size]`，本例是 `[1, 3, 40]`。

`inspect` 做的事就是：编码文本 → `torch.no_grad()` 下跑一次前向 → 打印参数量、输入形状、logits 形状与设备。`no_grad()` 是因为推理不需要梯度，不建计算图能省内存；这也解释了为什么推理不更新权重。

`[1, 3, 40]` 的含义可以这样记：1 条输入、3 个位置、每个位置 40 个候选分数。取最后一个位置（`logits[0, -1]`）做 `argmax`，就得到「下一个 token 是几号」。

### 2.4 为什么用随机权重：把下载问题隔离出去

`prepare` 里写了 `torch.manual_seed(42)`，然后直接构造 `LlamaForCausalLM(config)`，**不加载任何预训练权重**，并把来源写进 `PROVENANCE.json`：`kind` 为 `random-init`、`seed` 为 `42`、`pretrained` 为 `false`。

这样设计是为了让失败可归因：如果这一步就报错，问题一定在「依赖 / 张量形状 / 设备」，不可能在「下载」或「权重格式」。反面代价是输出毫无语义——用贪心解码时，模型每步都挑当前分数最高的 token，随机权重下往往反复挑同一个词，于是你会看到 `server server server`。这是**预期现象**，不是训练失败。

### 2.5 解码：从 logits 到文本

**greedy（贪心）解码**指每一步都选当前分数最高的那个 token，不做随机采样。`generate` 子命令固定 `do_sample=False`，生成 `--max-new-tokens` 个新 token 后，把输入 token 与输出 token 拼在一起再 `decode`。脚本调用的是 `tokenizer.decode(output[0], skip_special_tokens=True)`，所以 `<eos>`、`<pad>` 这类特殊 token 不会被打印。

`skip_special_tokens=True` 也解释了输出里为什么看不到 `<eos>`：即使模型生成了它，也会被过滤掉。

### 2.6 关键取舍

- **规模换可读性**：隐藏层 64、2 层、词表 40，让每一步形状都能口算；代价是完全不具备语言能力。
- **固定种子**：`seed=42` 保证同一环境下权重可复现，换机器或换 torch 版本仍可能不同。
- **贪心解码**：比采样更容易复现，便于第 02 章测量确定性。
- **`--device cpu`**：与第 00 章探测结论一致（`cuda_available=false`）；本机传 `cuda` 会在设备搬运时失败。
- **模型目录复用**：三个子命令默认都读 `.runtime\models\tiny-llama`，`prepare` 只需跑一次。

## 3. 动手实验

工作目录是仓库根下的 `labs`，解释器是上一级的 `.venv`。

### 步骤 1：进入 labs 并确认前置文件

```powershell
cd labs
Get-Location
Test-Path .\scripts\model_lab.py
```

第二条应为 `True`。`Get-Location` 必须是 `...\labs`，否则 `.runtime` 会落到别处。

### 步骤 2：创建微型模型（只跑一次）

```powershell
..\.venv\Scripts\python.exe scripts\model_lab.py prepare
```

脚本会：建 tokenizer → 用 `seed=42` 构造两层 Llama → 保存权重与配置到 `.runtime\models\tiny-llama` → 写 `PROVENANCE.json` → 打印参数量。输出会带一个 `Writing model shards` 进度条，那是 `safetensors` 的正常保存提示。

### 步骤 3：看一眼来源文件，确认不是预训练权重

```powershell
Get-Content .runtime\models\tiny-llama\PROVENANCE.json -Raw
```

应看到 `"kind": "random-init"`、`"seed": 42`、`"pretrained": false`。目录里同时会有 tokenizer 文件、`config.json` 与 `model.safetensors`。

### 步骤 4：跑一次前向，读形状

```powershell
..\.venv\Scripts\python.exe scripts\model_lab.py inspect
```

它打印一个 JSON，包含 `parameters`、`input_shape`、`logits_shape`、`device` 四个字段。这一步不生成文本，只做一次前向。

### 步骤 5：生成 4 个 token

```powershell
..\.venv\Scripts\python.exe scripts\model_lab.py generate --max-new-tokens 4
```

默认 `--text` 是 `user: hello`。用 4 个 token 而不是默认的 8，是为了让输出短到一眼能数清「新增了几个词」。

### 步骤 6：换一句输入，观察 token 数与词表的关系

```powershell
..\.venv\Scripts\python.exe scripts\model_lab.py inspect --text "deploy model server"
```

三个词都在词表里，`input_shape` 会变成 `[1, 3]`；把其中一个词换成词表外的词，token 数不变但内容会变成 `<unk>`。这验证了 2.1 的结论：长度由 tokenizer 决定。

## 4. 预期输出

步骤 2（本机真实输出）：

```text
prepared random tiny model -> D:\...\labs\.runtime\models\tiny-llama; parameters=87,360
```

步骤 4：

```json
{
  "parameters": 87360,
  "input_shape": [1, 3],
  "logits_shape": [1, 3, 40],
  "device": "cpu"
}
```

步骤 5：

```text
user : hello server server server server
```

逐项对照：

- 参数量 **87,360**，与 2.2 的手算一致；`parameters` 在这里是纯粹的整数，不带千分位。
- `input_shape` 为 **`[1, 3]`**：`user: hello` 被空格与标点切成 3 个 token。
- `logits_shape` 为 **`[1, 3, 40]`**：最后一维等于词表大小 40，不是 `hidden_size` 64。
- `device` 为 **`cpu`**：与第 00 章的 `cuda_available=false` 对应。
- 生成文本多出 **4** 个 token（`server server server server`），且重复同一个词——随机权重 + 贪心解码的典型结果。

## 5. 验收标准与常见坑

### 验收标准

- [ ] `prepare` 打印 `parameters=87,360`，并生成 `.runtime\models\tiny-llama`（含 tokenizer、`config.json`、`model.safetensors`、`PROVENANCE.json`）。
- [ ] `PROVENANCE.json` 的 `pretrained` 为 `false`、`seed` 为 `42`，能说明为什么必须为 `false`。
- [ ] `inspect` 退出码为 0，`device` 为 `cpu`，`input_shape` 为 `[1, 3]`、`logits_shape` 为 `[1, 3, 40]`。
- [ ] 能手算出 `2,560 + 32,768 + 49,152 + 320 + 2,560 = 87,360`。
- [ ] `generate --max-new-tokens 4` 输出以 `user : hello` 开头、后面恰好 4 个新 token，且不需要联网。
- [ ] 能明确说出：本章结果不能用于评价中文理解、问答质量或任何模型能力。

### 常见坑

| 症状 | 原因 | 解法 |
| --- | --- | --- |
| 手算参数量得 70,976，与 87,360 差 16,384 | 把 Llama 的 MLP 当成两个矩阵，漏了 `gate_proj` | 按 2.2 用 gate + up + down 三个矩阵重算 |
| 输出重复 `server server server`，怀疑模型坏了 | 随机权重 + 贪心解码 | 这是预期结果；本章只验链路，模型能力由后续章节的预训练权重负责 |
| 期待 `prepare` 下载 Llama 权重 | 误以为 `prepare` 是「拉模型」 | 它只造随机权重；要真实模型得自己准备权重，本仓库不分发权重 |
| 并发或换目录后 `FileNotFoundError` | `.runtime\models\tiny-llama` 没生成，或 cwd 不是 `labs` | 先 `cd labs`，再跑一次 `prepare` |
| `RuntimeError` 在设备搬运阶段 | 在本机传了 `--device cuda` | 保持 `cpu`；GPU 路径在第 00 章已标未验证 |
| logits 最后一维被当成 64 | 把 `hidden_size` 与 `vocab_size` 混淆 | 提示：最后一维永远等于 `vocab_size`，本模型是 40 |

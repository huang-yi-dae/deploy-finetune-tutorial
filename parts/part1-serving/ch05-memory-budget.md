# 第 05 章 显存预算：权重、KV 与激活分开算

> **验证边界**：**本机已验证** —— `memory_budget.py` 三组配置的真实运行与输出数值（含反例 5.72 GiB）。**未验证** —— GPU 实测峰值显存：本机 `torch 2.6.0+cpu`、`cuda_available=false`。因此本章的数字是**教学一阶估算 + 脚本真实运行**，不是 GPU 实测。

前面几章用的是 87,360 参数的微型 Llama，显存根本不是瓶颈。可一旦要上真实模型，第一个拦路的问题就变成：**权重、KV cache、激活加起来放得下吗？** 算错了的代价不是慢，是直接 OOM。

本章用一个纯 Python 脚本把配置换算成可检查的预算数字，重点不在精确，而在**把不同精度的项分开算**——这是最容易出错、也最能把估算从「对」变成「错一个量级」的地方。第 06 章在链路可运行的前提下引入量化，同时检查误差与延迟。

## 1. 本章目标

本章结束后，你应能做到：

- 分别说出权重、KV cache、激活、workspace、LoRA 优化器状态这五项各是什么、各随什么变化。
- 用 `memory_budget.py` 跑出三组配置的 `total_gib` 与 `headroom_gib`。
- 解释为什么 4bit 量化只改权重精度，KV 与激活的字节数必须单独指定。
- 说清本章数字的性质：教学一阶估算 + 脚本真实运行，**不是 GPU 实测**。
- 在没有可用 GPU 的机器上，知道哪些步骤照常能做、哪些必须换环境。

## 2. 原理讲解

### 2.1 五类占用各是什么

- **权重（weights）**：模型参数本身。占用 = 参数量 × 每参数字节数，与序列长度无关。
- **KV cache**：生成过程中为避免重复计算，把历史 Key 与 Value 缓存下来。占用随**层数、KV 头数、头维度、序列长度、batch** 线性增长——这是唯一一项随生成变长而持续膨胀的部分。
- **激活（activation）**：前向计算中产生的中间张量。训练时必须保存（为了反向传播），推理时通常可以边算边丢。
- **workspace**：框架运行时的临时工作空间。脚本固定记 **2 GiB**，这是一个占位常量，不是实测值。
- **LoRA 优化器状态**：训练时更新可训练参数所需的额外数据（fp32 主权重 + 梯度 + Adam 一阶/二阶动量），脚本按**每个可训练参数约 20 字节**估算。

### 2.2 核心取舍：精度必须分开算

这是本章最重要的一条。**`--bytes`（权重）、`--kv-bytes`、`--activation-bytes` 是三个独立参数**，改一个不会自动带动另两个。

原因在于量化的实际作用范围：常见的 4bit 量化（如 bitsandbytes）压的是**权重存储**，KV cache 与激活通常仍以 fp16/bf16（2 字节）保存。把 `0.5` 同时套到三项上，会得到一个**精度混用的低估**——数字更好看，但模型跑起来照样 OOM。

第 06 章的 CPU 动态 int8 是另一条路：它只覆盖 `torch.nn.Linear`，连 `Embedding`、`LayerNorm` 都不动。**任何量化结论都必须说明它量化了什么、没量化什么。**

### 2.3 脚本的公式（教学近似）

`memory_budget.py` 的计算：

```
weights     = params_b × 1e9 × weight_bytes
kv          = 2 × layers × kv_heads × head_dim × seq × batch × kv_bytes
activations = 12 × layers × seq × batch × hidden_size × activation_bytes   # 教学近似
workspace   = 2 GiB                                                          # 固定常量
lora        = lora_trainable × 20
total       = weights + kv + activations + workspace + lora
headroom    = vram − total
```

其中 `12 × ...` 是训练激活的粗略代理，**真实峰值取决于注意力实现与是否开梯度检查点**；`activations` 与 `workspace` 都不是实测值，要以 `torch.cuda.max_memory_allocated()` 校准。`headroom` 为负表示一阶估算已超预算。

### 2.4 24GB 单卡假设

本章三组命令都传 `--vram 24`，对应「单卡 24GB」的教学假设（来自课程的待确认项默认值）。`headroom_gib` 就是这个预算减去估算总量的剩余量。

但要注意：**24GB 是预算上限，不是可用显存**。驱动、CUDA 上下文、其他进程都会先占掉一部分，所以 `headroom` 应当留出余量，不能贴着上限排布。把 24GB 的结论直接套到 8GB 显卡上是无效的——需要重跑命令，而不是按比例缩放。

### 2.5 无 GPU 的降级路径

本机的实际情况是：有 NVIDIA GeForce RTX 4060 Laptop GPU（8188 MiB），但安装的 PyTorch 是 CPU 构建（`torch 2.6.0+cpu`），`cuda_available=false`。也就是说**硬件在、算力用不了**。对应三条路径：

1. **照常做（本章实验）**：`memory_budget.py` 是纯 Python，不 import torch，不依赖 GPU。**任何机器都能跑**，这正是把它单独抽成脚本的原因。
2. **换环境做（未验证）**：真实峰值必须在带 CUDA 的环境里，用 `torch.cuda.max_memory_allocated()` 测。本机没有做过，所以本章所有数字都标注为估算。
3. **继续用 CPU 走（可做）**：没有 GPU 时，第 01–04 章的微型模型链路全部照常运行；要跑真实 GPU 实验，需另行准备带 CUDA 的环境（例如云端 Notebook）。本教程不自动安装 CUDA 版 torch，也不覆盖已有环境。

## 3. 动手实验

### 3.1 三组显存估算

打开 PowerShell，从仓库根目录进入 labs：

```powershell
cd labs
..\.venv\Scripts\python.exe scripts\memory_budget.py --params-b 7 --bytes 2 --kv-bytes 2 --activation-bytes 2 --layers 32 --kv-heads 8 --head-dim 128 --hidden-size 4096 --seq 512 --vram 24
..\.venv\Scripts\python.exe scripts\memory_budget.py --params-b 7 --bytes 0.5 --kv-bytes 2 --activation-bytes 2 --layers 32 --kv-heads 8 --head-dim 128 --hidden-size 4096 --seq 512 --vram 24 --lora-trainable 4000000
..\.venv\Scripts\python.exe scripts\memory_budget.py --params-b 7 --bytes 0.5 --kv-bytes 2 --activation-bytes 2 --layers 32 --kv-heads 8 --head-dim 128 --hidden-size 4096 --seq 2048 --vram 24 --lora-trainable 4000000
```

- **当前目录**：仓库根下的 `labs`
- **解释器**：仓库根的 `.venv`（相对写法 `..\.venv\Scripts\python.exe`）
- **依赖文件**：本脚本只用标准库，无需额外依赖；三组命令的差异只在 `--bytes`、`--seq`、`--lora-trainable`
- **产物**：不写文件，直接打印 JSON 到标准输出

三条命令的唯一变量：第一条是 **BF16 权重、无 LoRA** 的基准；第二条把权重压到 **0.5 字节**并加入 **400 万可训练 LoRA 参数**；第三条在第二条基础上把序列长度从 512 提到 **2048**。

### 3.2 反例：精度混用会低估多少

把 `--kv-bytes` 与 `--activation-bytes` 也改成 0.5（**这是错误做法，只用来对照**）：

```powershell
cd labs
..\.venv\Scripts\python.exe scripts\memory_budget.py --params-b 7 --bytes 0.5 --kv-bytes 0.5 --activation-bytes 0.5 --layers 32 --kv-heads 8 --head-dim 128 --hidden-size 4096 --seq 512 --vram 24 --lora-trainable 4000000
```

### 3.3 确认本机的 GPU 可用性（降级路径的依据）

```powershell
cd labs
..\.venv\Scripts\python.exe scripts\environment_probe.py --json .runs\environment-check.json
```

- **产物**：`.runs\environment-check.json`
- 关注 `torch.cuda_available` 与 `packages.torch` 两个字段。

## 4. 预期输出

### 第一组：7B BF16，seq=512（本机实测）

```json
{
  "weights_gib": 13.04,
  "kv_gib": 0.0625,
  "activation_approx_gib": 1.5,
  "workspace_gib": 2.0,
  "lora_optimizer_gib": 0.0,
  "total_gib": 16.60,
  "budget_gib": 24.0,
  "headroom_gib": 7.40
}
```

**`total_gib` = 16.60 GiB**，`headroom_gib` ≈ 7.40。这一组里权重占了 13.04 GiB，是绝对大头。

### 第二组：7B 4bit 权重 + KV/激活 2 字节 + 400 万 LoRA 参数，seq=512（本机实测）

```json
{
  "weights_gib": 3.26,
  "kv_gib": 0.0625,
  "activation_approx_gib": 1.5,
  "workspace_gib": 2.0,
  "lora_optimizer_gib": 0.07,
  "total_gib": 6.90,
  "headroom_gib": 17.10
}
```

**`total_gib` = 6.90 GiB**。权重从 13.04 降到 3.26，但 KV、激活、workspace **一项都没变**——这就是「只量化权重」的含义。

### 第三组：同第二组，seq=2048（本机实测）

```json
{
  "weights_gib": 3.26,
  "kv_gib": 0.25,
  "activation_approx_gib": 6.0,
  "workspace_gib": 2.0,
  "lora_optimizer_gib": 0.07,
  "total_gib": 11.58,
  "headroom_gib": 12.42
}
```

**`total_gib` = 11.58 GiB**。序列长度翻 4 倍，KV 从 0.0625 涨到 0.25 GiB（×4），激活从 1.5 涨到 6.0 GiB（×4），权重不变。**长上下文的代价主要落在 KV 与激活上，不在权重上。**

### 反例：精度混用（本机实测，仅作对照）

`--kv-bytes 0.5 --activation-bytes 0.5` 时 `total_gib` = **5.72 GiB**（脚本实际输出 5.7248）。

这是**精度混用导致的低估**：把只适用于权重的 0.5 字节套到 KV 与激活上，凭空少算了约 1.18 GiB。**5.72 GiB 只作为反例保留，不是可用结论。**

### 环境探针

`torch.cuda_available` 为 `false`，`packages.torch` 为 `2.6.0+cpu`；同时 `nvidia_smi` 能读到 `NVIDIA GeForce RTX 4060 Laptop GPU, 8188 MiB`。两者同时成立说明：**有卡但 PyTorch 用不了它**，这正是 2.5 节降级路径的依据。

## 5. 验收标准与常见坑

### 验收标准

- [ ] 三条命令都能退出码 0，并输出 `weights_gib`、`kv_gib`、`activation_approx_gib`、`workspace_gib`、`lora_optimizer_gib`、`total_gib`、`headroom_gib`。
- [ ] 第一组 `total_gib` 为 **16.60**，第二组 **6.90**，第三组 **11.58**。
- [ ] 反例命令给出 **5.72**，并能说明它是精度混用的低估、不可采用。
- [ ] 能解释加入 LoRA 后 `headroom_gib` 为什么下降（`--lora-trainable` 按每参数约 20 字节计入）。
- [ ] 能指出 `activation_approx_gib` 与 `workspace_gib` 是教学近似，不是实测值。
- [ ] 能说明本机 `cuda_available=false`，因此这些是估算而非 GPU 实测，并说出真实峰值该怎么测。

### 验收边界重申

以上数值为**脚本真实运行的输出**（本机 Python 3.11.12，纯标准库），**但不是 GPU 实测峰值**。**未验证**：任何配置在真实 GPU 上的峰值显存、OOM 边界、`torch.cuda.max_memory_allocated()` 校准结果、8GB 及以下显卡的实际可行性。云端额度只做过公开页面调研，未注册领取。

### 常见坑

| 症状 | 原因 | 解法 |
|---|---|---|
| 估算值比实际小一个量级 | 把 0.5 字节同时套给权重、KV 与激活 | 三项精度分开传：`--bytes` 只管权重，`--kv-bytes`、`--activation-bytes` 各自独立 |
| 加了 LoRA 但 `lora_optimizer_gib` 几乎为 0 | 传的是总参数量而不是可训练参数量，或忘了传 | 只传 `--lora-trainable`（适配器的可训练参数），不传全部参数 |
| 长上下文一跑就 OOM，但估算说放得下 | 只改了权重精度，没重新估 `--seq` | 序列长度线性放大 KV 与激活，改上下文长度必须重跑估算 |
| 估算说放得下，上真机就 OOM | 一阶估算含近似项，且 `--vram 24` 是教学假设、不等于目标卡的可用显存 | 负 `headroom_gib` 当作明确超限信号；换成实际显存重跑，不要按比例缩放 |
| 把估算数字当成实测报告 | 激活与 workspace 是教学近似 | 在带 CUDA 的环境用 `torch.cuda.max_memory_allocated()` 测峰值，并注明测量条件 |

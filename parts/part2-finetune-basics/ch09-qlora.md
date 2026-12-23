# 第 09 章 QLoRA：4bit 基座加 LoRA 的结构验证

> **本机未验证 4bit 训练**。只验证了 preflight 脚本的结构检查；CUDA 与 bitsandbytes 不可用。

第 08 章的 LoRA 冻结基座权重，只训练低秩增量，省下了梯度与优化器状态的显存。但基座权重本身仍以 fp16 或 fp32 存储，对于大模型这是主要开销。QLoRA 把冻结的基座进一步量化到 4bit，目标是同时降低权重显存。

本章只做结构验证——检查配置字段和预检脚本，不执行实际训练。原因是当前环境的 PyTorch 是 CPU 构建，没有 CUDA，也没装 bitsandbytes。

## 1. 本章目标

本章结束后，你应能做到：

- 理解 QLoRA 如何降低基座权重显存。
- 会检查 NF4、double quant、gradient checkpointing 配置字段。
- 明确当前环境无法运行 4bit 训练的原因。
- 区分「结构验证」与「实际训练」的证据边界。

## 2. 原理讲解

### 2.1 4bit 量化与 NF4

4bit 量化把每个权重从 16 bit（fp16）压缩到 4 bit，存储降到原来的四分之一。但不是所有 4bit 都一样：

- **NF4（NormalFloat4）**：专为神经网络权重分布设计的 4bit 格式。权重通常服从正态分布，NF4 在这个分布上量化误差更小。
- **双重量化（double quant）**：量化常数本身也被量化，进一步压缩。

bitsandbytes 库提供了 NF4 量化的实现，需要 CUDA 和兼容的 GPU。

### 2.2 分页优化器

QLoRA 还引入了分页优化器（Paged Optimizer），利用 GPU 的统一内存特性，在显存紧张时自动将优化器状态换出到 CPU 内存。这可以避免 OOM，但会降低训练速度。

### 2.3 gradient checkpointing

梯度检查点用额外的重计算换取激活显存。前向传播时不保存所有中间激活，而是只在某些点保存检查点；反向传播时重新计算需要的激活。这可以显著降低激活显存，但增加了计算时间。

### 2.4 为什么本机无法运行

当前环境的限制：

- PyTorch 是 CPU 构建，没有 CUDA 支持。
- 没有安装 bitsandbytes（它需要 CUDA）。
- 没有兼容的 GPU。

因此，只能验证配置字段和预检脚本的逻辑，无法执行实际的 4bit 训练。

## 3. 动手实验

### 3.1 查看配置文件

打开 PowerShell，从仓库根目录进入 labs：

```powershell
cd labs
Get-Content configs\train_qlora_24gb.json
```

关键字段：

- `load_in_4bit: true`：启用 4bit 加载。
- `quantization_nf4: true`：使用 NF4 量化。
- `double_quant: true`：启用双重量化。
- `bnb_4bit_quant_type: "nf4"`：指定量化类型。
- `gradient_checkpointing: true`：启用梯度检查点。

### 3.2 运行结构预检

```powershell
cd labs
..\.venv\Scripts\python.exe scripts\qlora_preflight.py
```

预期输出类似：

```json
{
  "status": "structure_valid",
  "verification": "结构验证",
  "cuda_available": false,
  "bitsandbytes_available": false
}
```

### 3.3 尝试 require-ready 检查

```powershell
cd labs
..\.venv\Scripts\python.exe scripts\qlora_preflight.py --config configs\train_qlora_24gb.json --require-ready
```

预期结果：脚本以非零退出码退出，提示 CUDA 或 bitsandbytes 不可用。

**重要**：不要运行 `train_lora.py --config configs/train_qlora_24gb.json` 来「代替 QLoRA」。该脚本不会读取 4bit 相关配置，且模型路径指向未下载的 Qwen2.5-1.5B-Instruct。

## 4. 预期输出

- `qlora_preflight.py` 返回 `status: structure_valid`，`verification: 结构验证`。
- `--require-ready` 检查失败，报告 CUDA 或 bitsandbytes 不可用。
- 能逐项解释配置中的五个关键字段。

## 5. 验收标准与常见坑

验收标准：

- [ ] 预检返回 `status: structure_valid`、`verification: 结构验证`。
- [ ] 能解释 NF4、double quant、gradient checkpointing 的作用。
- [ ] 能说明当前环境无法运行 4bit 训练的具体原因。
- [ ] `--require-ready` 在当前环境非零退出。
- [ ] 不把结构验证等同于训练成功。

常见坑：

- 把结构预检当成训练成功。
- 在 Windows 上直接假定 bitsandbytes 可用；实际需要 CUDA 和特定安装步骤。
- 忽略 gradient checkpointing 带来的额外计算时间。
- 用 24GB 配置推断 8GB 显卡一定能运行；实际还需考虑模型大小和训练参数。
- 编造 bitsandbytes API 或参数细节；本机未验证，不应假装知道。

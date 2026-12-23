# 第 11 章 GPU 与 QLoRA 预检：区分配置与运行

> **结构验证**。QLoRA 配置字段与预检脚本已检查；GPU 安装流程**未验证**（PyTorch CUDA 版本下载未完成），bitsandbytes 未安装，GPU 推理与 QLoRA 训练均未运行。

第 10 章的量化实验运行在 CPU 上，还没有验证 GPU 训练链路。QLoRA 的基本思路是用 4bit 保存基座权重，再训练少量 LoRA 参数，从而降低权重显存。但配置写得出来，不代表当前环境执行得了。

本章把"配置结构完整"和"CUDA、bitsandbytes 等运行条件就绪"拆成两级预检。在开始微调之前，必须明确哪些结论只是结构检查，哪些训练过程仍未运行。

## 1. 本章目标

本章结束后，你应能做到：

- 会检查 CUDA、bitsandbytes 与 QLoRA 配置结构。
- 理解 8GB 显卡、24GB 配置和 Windows 支持边界。
- 能识别"预检通过"并不代表训练可运行。
- 理解分阶段安装策略与失败后的重试条件。

## 2. 原理讲解

### 2.1 CUDA 与 PyTorch GPU 版本

CUDA 是 NVIDIA 的并行计算平台，PyTorch 需要特定 CUDA 版本编译的 wheel 才能使用 GPU。`torch.cuda.is_available()` 返回 True 才代表当前 PyTorch 能调用 GPU。

本章本机环境：**CUDA 不可用**。原因：从 PyTorch 官方 cu124 索引安装 torch 2.6.0（约 2532.4MB）时下载未完成，已停止并清理。因此 GPU 相关内容为结构验证。

### 2.2 BitsAndBytes 与 NF4 量化

BitsAndBytes 是提供低比特量化能力的库；NF4 是面向神经网络权重分布设计的 4bit 量化类型；double quant 进一步压缩量化常数。QLoRA 通常采用 `load_in_4bit=true`、`bnb_4bit_quant_type=nf4`、`double_quant=true` 组合。

### 2.3 Gradient Checkpointing

Gradient checkpointing 用重新计算部分中间结果的方式换取显存，通常增加计算时间但显著降低激活显存占用。

### 2.4 两级预检

`qlora_preflight.py` 提供两级检查：

1. **普通预检**：检查配置是否包含 `load_in_4bit`、`quantization_nf4`、`double_quant`、`bnb_4bit_quant_type`、`gradient_checkpointing` 等键，并验证 `bnb_4bit_quant_type=nf4`。
2. **`--require-ready`**：进一步要求 `torch.cuda.is_available()` 返回 True 且 bitsandbytes 已安装。

该脚本不加载模型、不下载权重、不执行反向传播，只能证明配置结构完整。

### 2.5 关键超参

- `load_in_4bit=true`：以 4bit 加载基座权重。
- `double_quant=true`：进一步量化量化常数。
- `bnb_4bit_quant_type=nf4`：QLoRA 常用配置。
- `gradient_checkpointing=true`：用重计算换激活显存。
- 24GB 配置：是云端目标配置，不能直接视为 8GB Laptop GPU 的可行方案。

## 3. 动手实验

从仓库根目录进入 labs 后运行：

~~~powershell
cd labs
..\.venv\Scripts\python.exe scripts\environment_probe.py --json .runs\environment.json
..\.venv\Scripts\python.exe scripts\qlora_preflight.py --config configs\train_qlora_24gb.json
..\.venv\Scripts\python.exe scripts\qlora_preflight.py --config configs\train_qlora_24gb.json --require-ready
~~~

### 本机实测结果

**环境探测**：
- D 盘剩余：**53.86GB**
- 驱动版本：**576.57**
- GPU：**RTX 4060 Laptop**，显存 **8188MiB**
- CUDA 可用：**False**（PyTorch CUDA 版本未安装）

**普通预检**：
- 输出：`status=structure_valid`，`verification=结构验证`

**`--require-ready`**：
- 输出：非零退出，暴露 CUDA 或 bitsandbytes 缺失
- 这是预期边界，不应通过伪造 CUDA 状态绕过

### GPU 安装失败记录

本轮创建了独立 `.venv-gpu`（Python 3.11.12），从 PyTorch 官方 cu124 索引安装 torch 2.6.0（约 2532.4MB），**下载未完成、已停止并清理环境**。

**失败原因**：大文件下载在网络繁忙时易超时或中断。

**重试条件**：网络空闲时按分阶段安装策略重试（见仓库根目录 `GPU分阶段安装.md`）。本章不自动重试大下载。

## 4. 预期输出

### 普通预检输出示例

~~~json
{
  "status": "structure_valid",
  "verification": "结构验证",
  "checks": {
    "config_complete": true,
    "quantization_type_nf4": true,
    "cuda_available": false,
    "bitsandbytes_installed": false
  }
}
~~~

### `--require-ready` 输出

在 CUDA 不可用或 bitsandbytes 未安装时，脚本以非零退出，输出：

~~~json
{
  "status": "failed",
  "reason": "runtime_ready=false",
  "missing": ["cuda", "bitsandbytes"]
}
~~~

## 5. 验收标准与常见坑

### 验收标准

- [ ] 普通预检输出 `status=structure_valid`、`verification=结构验证`。
- [ ] `--require-ready` 在当前环境失败，并暴露 CUDA 或 bitsandbytes 缺失。
- [ ] 能说明 RTX 4060 8GB 不等于当前 torch 可用 CUDA。
- [ ] 不把 24GB 配置当作本机已验证训练配置。
- [ ] 云端 GPU、CUDA、驱动与 bitsandbytes 组合在运行前另行确认。
- [ ] 理解 GPU 安装流程为"未验证"，重试需在网络空闲时分阶段进行。

### 常见坑

| 症状 | 原因 | 解法 |
|------|------|------|
| 安装 bitsandbytes 后仍报错 | Windows 原生支持与 CUDA 版本兼容性问题 | 确认 bitsandbytes 支持 CUDA 版本，或使用 WSL2 |
| 预检通过但训练失败 | 预检只检查配置结构，不验证运行 | 需实际运行训练脚本验证 |
| 8GB 卡照搬 24GB 配置 | 序列长度与 batch 配置超出显存 | 根据显存调整 max_length、batch_size |
| 大文件下载超时 | 网络繁忙 | 网络空闲时分阶段安装 |
| 将预检脚本当作完整训练器 | 预检不加载模型、不执行反向传播 | 使用 train_qlora.py 进行真实训练 |

### 验证状态重申

**结构验证**：QLoRA 配置字段与预检脚本已检查。GPU 安装流程**未验证**（PyTorch CUDA 版本下载未完成），bitsandbytes 未安装，GPU 推理与 QLoRA 训练均未运行。后续 GPU 实验需在网络空闲时按分阶段安装策略重试。

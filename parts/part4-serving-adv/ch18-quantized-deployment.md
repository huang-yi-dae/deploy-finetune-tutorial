# 第 18 章 量化部署：从 CPU int8 到 GPU 4bit

> **验证边界**：**本机已验证**——CPU 动态 int8 量化的链路、logits 误差与前向延迟的真实测量（两次运行：初测与复测）。**未验证**——GPU 4bit 部署、bitsandbytes、QLoRA 训练（本机 CUDA 不可用、未安装 bitsandbytes）。

第 06 章用 `quant_lab.py` 验证了 CPU 动态 int8 量化：误差可测、延迟可测。但那只是量化的一个分支。本章把视角拉宽，从「量化在哪一步省什么」开始，梳理 PTQ/QAT、CPU int8、GGUF 量化族、bitsandbytes 4bit 的定位差异，以及精度损失如何验收。

## 1. 本章目标

本章结束后，你应能做到：

- 分别说出量化在「权重显存」「带宽」「算力」三项上各省什么、不省什么。
- 区分 PTQ（训练后量化）与 QAT（量化感知训练），说明各自的适用场景。
- 跑 `quant_lab.py`，读出 `max_abs_logit_error` 与 fp32/int8 的 `mean_ms`，解释为什么小模型上 int8 可能更慢。
- 区分 GGUF 量化族（q4_0、q5_1 等）与 bitsandbytes 4bit（NF4）的定位差异。
- 说明精度损失的验收方法：logits 误差、留出集指标。

## 2. 原理讲解

### 2.1 量化在哪一步省什么

量化的本质是用更少的比特表示数值。但「省什么」取决于「在哪个阶段」：

| 阶段 | 省什么 | 不省什么 |
|------|--------|----------|
| 权重存储 | 显存/内存占用（权重体积） | 计算（需要反量化） |
| 权重加载 | 带宽（从磁盘到内存的数据量） | 计算 |
| 计算（有量化算子时） | 算力（整数运算比浮点快） | 需要硬件支持 |

**关键洞察**：

- **省显存**：权重以低比特存储，直接减少显存占用。这是 QLoRA 的核心收益。
- **省带宽**：模型加载时数据量减少，启动更快。这是 GGUF 的核心收益。
- **省算力**：需要硬件支持量化算子（如 INT8 Tensor Core），否则需要反量化再计算，反而更慢。

因此，**不能笼统地说「量化加速推理」**——要看具体实现、硬件支持和模型规模。

### 2.2 PTQ vs QAT

**PTQ（Post-Training Quantization，训练后量化）**：

- **流程**：训练完成后，对权重进行量化，可能用少量校准数据统计激活范围。
- **优点**：不需要重新训练，成本低。
- **缺点**：精度损失可能较大，尤其是低比特（<8bit）。
- **代表**：GGUF 量化、CPU 动态 int8、bitsandbytes 4bit。

**QAT（Quantization-Aware Training，量化感知训练）**：

- **流程**：训练过程中模拟量化误差，让模型学会适应量化。
- **优点**：精度损失更小。
- **缺点**：需要重新训练，成本高。
- **代表**：部分框架支持的 QAT 流程（未获取具体实现）。

本教程只涉及 PTQ。QAT 属于训练阶段的优化，不在部署章节范围内。

### 2.3 CPU 动态 int8：已验证的路径

第 06 章已验证的 `quant_lab.py` 流程：

1. 加载微型 Llama（87,360 参数）。
2. 用 `torch.ao.quantization.quantize_dynamic` 对 `torch.nn.Linear` 进行动态 int8 量化。
3. 比较 fp32 与 int8 的 logits 误差与延迟。

**实测结果（两次运行）**：

| 运行 | fp32 mean_ms | int8 mean_ms | max_abs_logit_error |
|------|--------------|--------------|---------------------|
| 初测 | 13.711 | 18.745 | 0.012733310461044312 |
| 复测 | 4.435 | 7.999 | 0.012733310461044312 |

**关键观察**：

1. **误差稳定**：两次运行的 `max_abs_logit_error` 完全相同，说明误差由量化本身决定，对机器负载不敏感。
2. **延迟不稳定**：两次运行的 fp32/int8 延迟差异很大，说明延迟对机器负载高度敏感。
3. **int8 更慢**：在微型模型上，int8 前向比 fp32 慢。这是有效观察，不是异常——量化调度的固定开销盖过了省下来的计算。

**结论**：CPU 动态 int8 量化在小模型上未必加速，但误差可控。是否采用要看具体场景。

### 2.4 GGUF 量化族：CPU/GPU 部署的轻量选择

GGUF 是 llama.cpp 的模型格式，支持多种量化精度：

| 量化类型 | 比特数 | 特点 |
|----------|--------|------|
| q4_0 | 4bit | 最小体积，精度损失最大 |
| q4_1 | 4bit | 有缩放因子，精度略好 |
| q5_0 | 5bit | 体积与精度折中 |
| q5_1 | 5bit | 有缩放因子 |
| q8_0 | 8bit | 精度损失最小 |

（具体量化类型以 llama.cpp 文档为准，本教程未验证）

**GGUF 的定位**：

- **离线量化**：模型转换时量化，推理时直接加载。
- **CPU 友好**：最初为 CPU 设计，后扩展到 GPU。
- **易部署**：单一文件包含模型、词表、配置。

**与 bitsandbytes 的区别**：

- GGUF 是**部署时量化**，模型已预先量化。
- bitsandbytes 是**加载时量化**，在 GPU 上动态量化 fp16/bf16 权重。

### 2.5 bitsandbytes 4bit（NF4）：QLoRA 的基础

**bitsandbytes** 提供在 GPU 上动态量化权重的能力：

- **NF4（NormalFloat 4bit）**：针对神经网络权重分布设计的 4bit 类型，比普通 INT4 精度更高。
- **double quant**：进一步量化量化常数，节省更多显存。
- **分页优化器**：在显存不足时将优化器状态换出到 CPU 内存。

**QLoRA 的核心思路**：

1. 基座模型以 4bit 加载（`load_in_4bit=True`）。
2. LoRA 参数以 fp16/bf16 训练。
3. 显存占用 = 4bit 权重 + 16bit LoRA + 优化器状态。

**未验证**：本机 CUDA 不可用，bitsandbytes 未安装，以上为文档描述，未实测。

### 2.6 精度损失如何验收

量化是有损变换，必须验收精度损失。两种方法：

**1. Logits 误差（点对点）**

对同一输入，比较量化前后模型的 logits：

```
max_abs_logit_error = max(|logits_fp32 - logits_quant|)
```

这是 `quant_lab.py` 的方法。优点是可自动化、可复现；缺点是只反映单点，不反映下游任务表现。

**2. 留出集指标（端到端）**

在留出数据集上评估量化前后模型的任务指标（准确率、F1、困惑度等）。这更贴近真实表现，但需要评估流程。

**建议**：

- 开发阶段：用 logits 误差做回归守卫，确保量化不引入意外误差。
- 上线前：用留出集指标验收，确保任务表现可接受。

## 3. 动手实验

### 3.1 CPU 动态 int8 量化

打开 PowerShell，从仓库根目录进入 labs：

```powershell
cd labs
..\.venv\Scripts\python.exe scripts\quant_lab.py
```

- **当前目录**：仓库根下的 `labs`
- **解释器**：仓库根的 `.venv`（相对写法 `..\.venv\Scripts\python.exe`）
- **依赖文件**：`labs\requirements.txt`（torch 2.6.0+cpu、transformers 5.6.0）
- **产物**：不写文件，直接打印 JSON 到标准输出
- **模型**：默认 `.runtime\models\tiny-llama`

### 3.2 对照：换模型目录

```powershell
cd labs
..\.venv\Scripts\python.exe scripts\quant_lab.py --model .runtime\models\tiny-llama-merged --runs 5
```

不同权重的量化误差不同，比较时需固定模型。

### 3.3 验证 GPU 可用性

```powershell
cd labs
..\.venv\Scripts\python.exe scripts\gpu_lab.py --model .runtime\models\tiny-llama
```

如果输出 `CUDA unavailable`，则 GPU 相关量化路径在本机无法验证。

## 4. 预期输出

### quant_lab.py 输出（本机实测记录）

**初测**：

```json
{
  "status": "passed",
  "backend": "cpu",
  "timings": {
    "fp32": {
      "mean_ms": 13.711,
      "max_abs_logit_error": 0.0
    },
    "int8": {
      "mean_ms": 18.745,
      "max_abs_logit_error": 0.012733310461044312
    }
  },
  "persisted": false,
  "note": "动态量化只覆盖 Linear；不是 GPU bitsandbytes 4bit，也不代表大模型加速结论。"
}
```

**复测**：

```json
{
  "status": "passed",
  "backend": "cpu",
  "timings": {
    "fp32": {
      "mean_ms": 4.435,
      "max_abs_logit_error": 0.0
    },
    "int8": {
      "mean_ms": 7.999,
      "max_abs_logit_error": 0.012733310461044312
    }
  },
  "persisted": false
}
```

### 关键观察

1. **误差一致**：`max_abs_logit_error` 两次运行完全相同。
2. **延迟变化**：两次运行的绝对延迟差异大，但 int8 总是比 fp32 慢。
3. **结论**：微型模型上 CPU int8 量化未带来加速，这是有效观察。

### gpu_lab.py 在无 CUDA 环境的输出

```
CUDA unavailable; GPU path remains unverified
```

### 未验证的 GPU 4bit 路径

bitsandbytes 4bit（NF4）部署路径：

- **前置条件**：CUDA 可用、bitsandbytes 已安装。
- **加载方式**：`AutoModelForCausalLM.from_pretrained(..., load_in_4bit=True)`。
- **验证方法**：显存占用、logits 误差、端到端指标。

本机 CUDA 不可用，以上为文档描述，未实测。

## 5. 验收标准与常见坑

### 验收标准

- [ ] 能说出量化在权重显存、带宽、算力三项上各省什么、不省什么。
- [ ] 能区分 PTQ 与 QAT，说明各自的适用场景。
- [ ] 能运行 `quant_lab.py` 并读出 `max_abs_logit_error` 与延迟。
- [ ] 能解释为什么小模型上 int8 可能更慢。
- [ ] 能区分 GGUF 量化与 bitsandbytes 4bit 的定位。
- [ ] 能说明精度损失的两种验收方法。

### 常见坑

1. **以为量化一定加速**
   - 症状：说「int8 量化能加速推理」。
   - 原因：量化需要硬件支持量化算子，否则反量化开销可能抵消收益。
   - 解法：实际测量延迟，不要假设。

2. **混淆 GGUF 与 bitsandbytes**
   - 症状：说「用 GGUF 做 QLoRA」。
   - 原因：GGUF 是离线量化格式，bitsandbytes 是加载时量化，两者不兼容。
   - 解法：区分「部署时量化」（GGUF）与「训练时量化」（bitsandbytes）。

3. **只看延迟不看误差**
   - 症状：只报延迟，不报 logits 误差或端到端指标。
   - 原因：量化是有损变换，误差必须验收。
   - 解法：延迟和误差必须成对报告。

4. **把小模型结论外推到大模型**
   - 症状：说「int8 量化会变慢，所以不用」。
   - 原因：小模型上量化开销占比高，大模型上可能相反。
   - 解法：在目标规模上实测，不外推。

5. **忽略精度类型**
   - 症状：说「4bit 量化」。
   - 原因：4bit 有多种类型（q4_0、q4_1、NF4），精度和表现不同。
   - 解法：具体说明是哪种 4bit 类型。

6. **以为 CPU int8 与 GPU 4bit 等价**
   - 症状：说「第 06 章验证了量化，所以 QLoRA 也能用」。
   - 原因：CPU int8 动态量化与 GPU 4bit 是完全不同的技术栈。
   - 解法：区分验证边界，不要跨栈外推。

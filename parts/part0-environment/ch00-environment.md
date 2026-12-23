# 第 00 章 环境与设备：先证明实验可复现，再谈跑得快不快

> **验证边界**：环境探针与 GPU 阻断提示**本机已验证**（探针已实际运行并写出 `.runs/environment.json`）；CUDA 推理、GPU 显存峰值**未验证**，因为本机 PyTorch 是 CPU 构建，`torch.cuda.is_available()` 为 `false`。

这是整个教程的起点，也是唯一一章不碰模型的章节。同一行命令在两台机器上跑出两个结果，几乎总是因为用了不同的解释器、不同的依赖版本，或者程序根本看不到 GPU。本章只做一件事：把「这台机器现在能跑什么」写成一份可以反复对照的文件。第 01 章会用同一个解释器创建微型模型，所以这里必须先固定环境，而不是先写推理代码。

一个常见的误判是从显卡型号推断能力：机器上确实有 RTX 4060 Laptop，但装的是 `torch 2.6.0+cpu`，于是所有 `cuda` 设备调用都会失败。把这条边界写清楚，后面每一章的「已验证 / 未验证」标注才有依据。

## 1. 本章目标

本章结束后，你应能做到：

- 用 `scripts\environment_probe.py` 生成 `.runs\environment.json`，并从中读出 `python`、`executable`、`torch.cuda_available` 三项。
- 明确区分「nvidia-smi 能看到显卡」与「`torch.cuda.is_available()` 为 `true`」，并用本机输出证明二者不一致。
- 把 `ram_gb=15.24` 与 `8188 MiB` 显存折算成后续实验的预算上限，说出哪些实验必须留在 CPU。
- 用 `scripts\gpu_lab.py` 复现一次「GPU 路径不可用」的非零退出，把它当成预期结果而不是故障。
- 在版本不符时选择「记录并降级」而不是「升级依赖」，保证后续数字可复现。

## 2. 原理讲解

### 2.1 三个层次：解释器、CUDA 平台、torch 构建

先引入三个术语，后面会反复用到。

- **解释器**：真正执行 `python xxx.py` 的那个程序。Windows 上可能同时存在系统 Python、conda 环境、项目虚拟环境，它们装的依赖互不相通。
- **CUDA**：NVIDIA 提供的 GPU 并行计算平台。显卡驱动、CUDA 运行时、编译进 PyTorch 的 CUDA 版本是三个不同的东西。
- **torch 构建**：`pip install` 时装下的那份 PyTorch 二进制。装 `+cpu` 后缀的版本时，它**不带** CUDA 代码路径，无论机器上插了什么卡。

顺带把单位也说清：`ram_gb` 里的 `15.24` 是按 GiB 计的 2 的幂单位，`nvidia_smi` 报的 `8188 MiB` 同理，而硬盘厂商标注的是 10 的幂 GB。两者相差约 7%，在本教程里不影响判断，但**引用时必须带单位**，不要把 `15.24` 当成 15.24 个十进制 GB。

这三层解释了本章最核心的现象：`nvidia-smi` 走的是驱动层，能列出 `NVIDIA GeForce RTX 4060 Laptop GPU, 8188 MiB, 576.57`；而 `torch.cuda.is_available()` 问的是「我这份 torch 构建里有没有可用的 CUDA」。本机 `cuda_build` 为 `null`、`cuda_available` 为 `false`、`gpu_name` 为 `null`，于是问题不在显卡，而在安装的构建。

### 2.2 为什么探针只读不装

`environment_probe.py` 的定位是**诊断**，不是**修复**：它不装包、不下载权重、不改环境变量，只读当前进程能看到的事实，写进 JSON。这样设计有两个理由：

1. 诊断和修复混在一起时，出问题时无法判断是环境坏了还是修复动作改坏了。
2. 环境快照要能和后续实验数字一起留档。如果探针顺手升级了 `transformers`，第 01 章之后的输出就不再对应同一份环境。

脚本读取的字段包括：解释器版本与绝对路径、平台、CPU 核数、内存、磁盘剩余、关键包版本、`torch` 的版本与 CUDA 信息，以及 `nvidia-smi` 的原始输出与退出码。其中 `pytest` 会是 `null`，因为本机没有安装它——`null` 本身就是有效信息，说明「这个包没装」，而不是「探针失败」。

### 2.3 设备选择：为什么本机固定 CPU

后续脚本的 `--device` 默认值都是 `cpu`，这不是保守，而是与本机构建对齐：既然 `cuda_build` 是 `null`，指定 `--device cuda` 只会在第一次算子调用时抛出错误。与其在半路失败，不如在入口处就选 CPU，把「能不能上 GPU」变成一个显式的、可检查的前置条件。

设备选择的判断顺序建议固定为：

1. 看 `torch.cuda_available`，不看显卡型号。
2. 为 `false` 时只走 CPU 路径，并把实验规模压到 CPU 能承受的量级（第 01 章的微型模型只有 87,360 个参数，正是为此）。
3. 需要 GPU 的章节（QLoRA、显存峰值）显式标注「未验证」，不写成「已通过」。

后续所有带设备的脚本（`model_lab.py` 的 `inspect/generate/benchmark`、`serve.py`）都提供 `--device` 参数，默认 `cpu`。在本机**显式写 `--device cpu`** 比依赖默认值更好：它把「我知道这台机器只有 CPU」写进了命令，别人复制时不会误以为你在偷偷用 GPU。反之，在本机传 `--device cuda` 会在模型搬运到设备时失败，报错信息取决于 torch 版本，本章不给出具体报错文本（未实测）。

### 2.4 CPU 降级路径：能跑什么、不能跑什么

降级不是「凑合」，而是把实验分成两档：

- **CPU 可完成**：环境探测、微型模型的前向与生成、进程内 benchmark、HTTP 服务封装、显存**估算**、CPU 上的 LoRA 训练。这些在第 01–06 章都会实际跑通。
- **需要 GPU / 未验证**：CUDA 推理延迟、`torch.cuda.max_memory_allocated` 的真实峰值、4bit 量化在 GPU 上的收益、QLoRA 训练。本机这些路径全部标注未验证，原因统一是「当前 torch 为 CPU 构建」，而不是「结果不好」。

### 2.5 关键取舍

- **解释器固定**：全书统一用仓库根 `.venv`。省略路径前缀直接敲 `python`，很可能命中系统环境，装出来的版本对不上。
- **离线优先**：探针和后续 `model_lab.py prepare` 都只用本地资源，首次运行不需要联网，避免把网络问题混进环境问题。
- **证据落盘**：探针输出写到 `.runs\environment.json`，而不是只打印到终端。终端会被清屏、会被复制丢行，文件不会。
- **验证粒度**：「版本正确」不等于「CUDA 可用」；「CUDA 可用」也不等于「bitsandbytes 可用」。每加一层能力都要单独验。

## 3. 动手实验

所有命令的工作目录都是仓库根下的 `labs`。解释器用上一级目录里的 `.venv`，所以路径写成 `..\.venv\Scripts\python.exe`。

### 步骤 0：确认解释器来自仓库根 .venv

在进入 labs 之前，先确认 `.venv` 存在且能被调起：

```powershell
Test-Path .\.venv\Scripts\python.exe
.\.venv\Scripts\python.exe -c "import sys; print(sys.version)"
```

第二条命令应打印 `3.11.12` 开头的一行。若它是 `False` 或版本不是 3.11.x，先停下来修环境，不要继续后面的章节——后面的 87,360 参数、logits 形状等数字都以这套依赖为前提。

### 步骤 1：进入 labs

```powershell
cd labs
```

确认当前目录正确，避免把 `.runs` 写到别处：

```powershell
Get-Location
Test-Path .\scripts\environment_probe.py
```

两条输出应分别是你本机的 `...\labs` 与 `True`。

### 步骤 2：运行环境探针并写出证据文件

```powershell
..\.venv\Scripts\python.exe scripts\environment_probe.py --json .runs\environment.json
```

脚本不下载、不安装，只读取当前进程可见的信息，然后把同一份 JSON 既打印到终端、又写进 `.runs\environment.json`。

### 步骤 3：从文件里读出三个关键字段

不靠肉眼看终端滚屏，直接解析文件：

```powershell
$env0 = Get-Content .runs\environment.json -Raw | ConvertFrom-Json
$env0.python
$env0.executable
$env0.torch.cuda_available
```

`executable` 必须指向仓库根的 `.venv`。如果它指向别的 Python，后面所有版本号都不能作为基线。

### 步骤 4：把「显卡存在」和「GPU 可用」分开验证

```powershell
$env0.nvidia_smi.raw
$env0.torch.cuda_build
$null -eq $env0.torch.cuda_build
```

第一行会打印显卡型号与显存，最后一行在本机是 `True`——意思是「这份 torch 根本没有 CUDA 构建」。

### 步骤 5：复现一次 GPU 路径的预期失败

```powershell
..\.venv\Scripts\python.exe scripts\gpu_lab.py
"EXIT=$LASTEXITCODE"
```

这条命令**应该失败**。脚本开头就检查 `torch.cuda.is_available()`，不可用则直接退出并给出原因。看到非零退出码说明边界被正确守住了；如果它「成功」了，反而要怀疑环境被改动。

### 步骤 6：留档

把第 02 步的 JSON 与第 05 步的退出码一起记进你的实验笔记。后续任何一章数字异常，第一件事都是回到这份快照对照版本。

建议按下面的最小台账记录，字段少但够用：

| 记录项 | 本机值 | 用途 |
| --- | --- | --- |
| 解释器 | `.venv` 下 Python 3.11.12 | 复现前提 |
| torch | 2.6.0+cpu | 能否用 CUDA 的唯一依据 |
| 显卡 / 显存 | RTX 4060 Laptop GPU, 8188 MiB | 未来 GPU 实验的物理上限（当前未验证） |
| 内存 | 15.24 GB | CPU 实验的时间成本上限 |
| CUDA 路径 | 退出码 1，未验证 | 不得声称已跑 GPU |

这份台账不是流程负担：第 02 章的 benchmark 耗时、第 05 章的显存估算，都要靠它说明「这些数字是在什么条件下得到的」。

## 4. 预期输出

第 02 步的 JSON 形如（本机真实输出，字段顺序可能略有差异）：

```json
{
  "python": "3.11.12",
  "executable": "D:\\...\\部署与微调\\.venv\\Scripts\\python.exe",
  "platform": "Windows-10-10.0.26300-SP0",
  "cpu_count": 16,
  "ram_gb": 15.24,
  "disk_free_gb": 48.5,
  "packages": {
    "torch": "2.6.0+cpu",
    "transformers": "5.6.0",
    "accelerate": "1.11.0",
    "peft": "0.18.1",
    "fastapi": "0.151.0",
    "uvicorn": "0.54.0",
    "pytest": null
  },
  "torch": {
    "version": "2.6.0+cpu",
    "cuda_build": null,
    "cuda_available": false,
    "gpu_name": null
  },
  "nvidia_smi": {
    "raw": "NVIDIA GeForce RTX 4060 Laptop GPU, 8188 MiB, 576.57",
    "exit_code": 0
  },
  "verification": "本机已验证"
}
```

第 05 步的终端输出只有两行：

```text
CUDA unavailable; GPU path remains unverified
EXIT=1
```

要点对照：

- `python` 为 `3.11.12`，`torch` 为 `2.6.0+cpu`，`cuda_build` 为 `null`，`cuda_available` 为 `false`。
- `nvidia_smi.exit_code` 为 `0` 且 `raw` 里有 `8188 MiB`，说明「显卡在、驱动在、torch 用不上」三者同时成立。
- `ram_gb` 为 `15.24`，`disk_free_gb` 约为 `48.5`：这是后续所有实验的物理上限。
- `gpu_lab.py` 退出码为 `1`，信息为 `CUDA unavailable; GPU path remains unverified`。
- `packages.pytest` 为 `null`：本机没装 pytest，这是缺失，不是探针异常。
- `time_utc` 每次运行都会变，比较两次快照时忽略它，只看版本与设备字段。

## 5. 验收标准与常见坑

### 验收标准

- [ ] `scripts\environment_probe.py` 退出码为 0，并且 `.runs\environment.json` 被创建或更新。
- [ ] 从 JSON 读出的 `python` 是 `3.11.12`，`executable` 指向仓库根 `.venv` 而不是系统 Python。
- [ ] `torch` 为 `2.6.0+cpu`、`cuda_build` 为 `null`、`cuda_available` 为 `false`、`gpu_name` 为 `null`。
- [ ] 能同时报出 `nvidia_smi.raw` 里的 `8188 MiB` 和 `cuda_available=false`，并解释二者为什么可以并存。
- [ ] `scripts\gpu_lab.py` 以退出码 1 结束，并打印 `CUDA unavailable; GPU path remains unverified`。
- [ ] 能说出后续哪些实验留在 CPU、哪些标注为未验证及原因。

### 常见坑

| 症状 | 原因 | 解法 |
| --- | --- | --- |
| `ModuleNotFoundError: torch` 或版本对不上 | 直接敲 `python`，命中了系统解释器 | 一律带上 `..\.venv\Scripts\python.exe`，并用 `executable` 字段确认 |
| 认为「有 4060 就能跑 CUDA」 | 把驱动层信息当成 torch 构建信息 | 看 `torch.cuda_build` 是否为 `null`；本机为 `null`，只能走 CPU |
| `gpu_lab.py` 非零退出被当成故障去修 | 把预期边界当成 bug | 先读提示语，再确认 `cuda_available`；这是设计好的阻断，不要伪造 CUDA 状态绕过 |
| 为了「修好环境」升级 `torch` / `transformers` | 想让报错消失 | 记录并降级到 CPU 路径；升级会让后续章节数字失去可比性 |
| 把 `.runs\environment.json` 写到仓库根 | 没先 `cd labs` | 每条命令前确认 `Get-Location` 是 `...\labs` |
| 在 Windows 上假定 bitsandbytes 4bit 与 Linux 一致 | 平台支持差异 | 视为未验证；需要 GPU 量化时先单独预检（第 11 章） |
| 引用内存 / 显存时不带单位 | GiB 与 GB 混用 | 统一写成 `15.24 GB` 内存（探针 `ram_gb`）与 `8188 MiB` 显存（nvidia-smi） |

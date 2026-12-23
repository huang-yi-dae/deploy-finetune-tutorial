# GPU 分阶段安装指引（未自动执行）

> 本轮已尝试独立 CUDA 环境，但约 2.5GB 的 torch 下载未在执行窗口内完成，已停止并清理。以下是留给用户网络空闲时的手动流程，**未在本机完整验证**。不要用 GPU 版 torch 覆盖仓库根共享 `.venv` 里已验证的 CPU 版。

## 0. 先核对

    nvidia-smi
    Get-PSDrive D

本机驱动 576.57，RTX 4060 Laptop 8188MiB。确认磁盘至少留 15GB，记录驱动版本。

## 1. 创建独立环境

    cd <仓库根>
    .\.venv\Scripts\python.exe -m venv .venv-gpu
    .\.venv-gpu\Scripts\python.exe -m pip install --upgrade pip

## 2. 先装 CUDA 版 PyTorch

官方 cu124 索引（驱动需支持对应 CUDA 运行时）：

    .\.venv-gpu\Scripts\python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124

不要在共享 `.venv` 里执行，也不要用 CPU 索引覆盖已有 CUDA 包。

## 3. 验证 CUDA

    .\.venv-gpu\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"

预期 torch 版本带 +cu124、torch.version.cuda 为 12.4、cuda.is_available() 为 True。若为 False，停止并排查驱动/运行时，不继续安装训练依赖。

## 4. 再装训练与服务依赖

    .\.venv-gpu\Scripts\python.exe -m pip install transformers==5.6.0 peft==0.18.1 accelerate==1.11.0 fastapi==0.151.0 uvicorn==0.54.0
    .\.venv-gpu\Scripts\python.exe -m pip install bitsandbytes

bitsandbytes 的 Windows/CUDA 组合需单独验证：

    .\.venv-gpu\Scripts\python.exe -c "import bitsandbytes as bnb; print(bnb.__version__)"

## 5. 真实 GPU 实验

    cd labs
    ..\.venv-gpu\Scripts\python.exe scripts\gpu_lab.py --model .runtime\models\tiny-llama
    ..\.venv-gpu\Scripts\python.exe scripts\qlora_preflight.py --config configs\train_qlora_24gb.json --require-ready
    ..\.venv-gpu\Scripts\python.exe scripts\train_qlora.py --config configs\train_qlora_tiny_gpu.json

只有命令真实退出 0 且报告包含 peak_allocated_bytes、loss 记录，才能把 07/11 章升级为“本机已验证”。任何下载失败、超时或 OOM 都保留日志并停止，不要回退去改共享 `.venv`。

## 官方来源

- [PyTorch 官方安装索引](https://pytorch.org/get-started/locally/)
- [PyTorch cu124 索引](https://download.pytorch.org/whl/cu124)
- [bitsandbytes 官方仓库](https://github.com/bitsandbytes-foundation/bitsandbytes)

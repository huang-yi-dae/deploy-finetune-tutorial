# 第 00 章自测题：环境自检

> 验证边界：**本机已验证**环境探针及 CPU 软件版本；**未验证**云端 GPU 环境。答案中的本机事实只用于说明当前实验环境，不能外推为所有机器状态。

## 自测题 1：为什么必须固定解释器和项目根目录？

**参考答案**：本仓库共用仓库根的一份 `.venv`（`extensions/rag/` 也用它）。直接调用 `python` 可能命中系统或其他虚拟环境，导致包版本、设备与输出路径不同。应从仓库根的 `labs/` 目录使用 `..\.venv\Scripts\python.exe`，并把相对路径统一解释为 `labs/` 下的路径。这样才能让环境探针、模型脚本和服务脚本看到同一套依赖与文件。

**评分点**：
- 指出固定解释器路径（2 分）。
- 指出固定项目根目录、避免相对路径漂移（2 分）。
- 说明版本或路径不一致会破坏可复现性（1 分）。

## 自测题 2：环境探针应生成什么，关键字段有哪些？

**参考答案**：从项目根目录运行 environment_probe.py --json .runs\environment.json，退出码应为 0，并生成 JSON。关键字段包括 python、packages、torch.cuda_build、torch.cuda_available 和 nvidia_smi。当前本机记录为 Python 3.11.12、torch 2.6.0+cpu、transformers 5.6.0、peft 0.18.1，CUDA 不可用。

**评分点**：
- 写对输出文件 .runs/environment.json（2 分）。
- 列出 Python、包版本、CUDA 构建、CUDA 可用性、nvidia-smi（2 分）。
- 说明退出码与 JSON 必须同时留存（1 分）。

## 自测题 3：为什么 RTX 4060 可见，却不代表能跑 CUDA 训练？

**参考答案**：nvidia-smi 只能说明操作系统或驱动层能看到显卡；PyTorch 是否能使用 CUDA 取决于当前安装的 torch 构建、CUDA 运行时与驱动兼容性。本机 torch 是 2.6.0+cpu，cuda_build 为 null、cuda_available 为 false，因此不能执行 CUDA 训练。不能仅凭显卡型号或 nvidia-smi 成功推断训练可用。

**评分点**：
- 区分 nvidia-smi 与 torch.cuda.is_available（3 分）。
- 指出本机是 CPU 版 PyTorch（1 分）。
- 明确不能强行指定 CUDA 或伪造可用状态（1 分）。

## 自测题 4：发现版本不符时，是否应直接升级依赖？

**参考答案**：不应直接升级。先记录当前解释器、版本、命令和退出码，判断是调用错环境还是项目锁定版本不匹配。自动升级可能改变 transformers、peft、torch 的行为，破坏已有产物和后续复现。正确做法是恢复既定环境，或在单独环境做受控对比并记录差异。

**评分点**：
- 反对无记录地自动升级（2 分）。
- 强调先定位解释器与版本来源（2 分）。
- 说明升级会破坏可复现性，需要受控记录（1 分）。

# 大模型部署与微调 · Zero to Serving

一套从零开始的动手教程：从环境自检、推理、HTTP 服务、量化与显存，走过 LoRA/QLoRA、评估、合并部署，最后把微调出的模型接回本仓库自带的 RAG 服务，形成端到端闭环。

> 本项目不是 SGLang 官方课程，也不冒充某个上游教程。结构借鉴「Zero to SGLang」式的渐进 Part/章节组织，只参考讲述方式，不复制其原文或代码。

## 适合谁

- 下学期要学「大模型部署与微调」，希望一边学原理一边动手验证。
- 会基本 Python、能用终端；了解矩阵乘法、神经网络和 HTTP 即可。
- 想理解部署与微调的完整链路，而不只是调用一个聊天 API。

## 目录结构

```text
仓库根
├── README.md                    入口：导航表、上手路径、硬件假设
├── AGENTS.md / CLAUDE.md        协作规则
├── parts/                       章节正文（纯教程）
│   ├── part0-environment/       环境与硬件自检
│   ├── part1-serving/           推理部署入门
│   ├── part2-finetune-basics/   微调原理与最小实现
│   ├── part3-finetune/          微调实战
│   ├── part4-serving-adv/       部署进阶
│   ├── part5-cloud/             云端实验
│   └── part6-capstone/          综合项目
├── labs/                        全教程共享实验台
│   ├── scripts/ configs/ data/  实验脚本、配置、数据集
│   ├── run_smoke.ps1            一键冒烟
│   └── .runtime/ .runs/         运行产物与证据（不入库）
├── docs/                        验证报告、16 周计划、GPU 安装、云端额度、待你确认、答案
└── extensions/rag/              RAG 拓展模块（服务 + 前端界面，自持）
```

## Part 与章节导航

| Part | 章节 | 学什么 | 对应实验 | 验收方式 |
|---|---|---|---|---|
| **0 环境与硬件自检** | ch00 环境自检 | Python/依赖/GPU 探测、设备选择、CPU 降级 | `environment_probe.py` | 环境 JSON 可读，CUDA 状态与 GPU 型号如实记录 |
| **1 推理部署入门** | ch01 推理基础 | 张量、logits、第一次前向 | `model_lab.py` | 参数量 87,360、logits 形状 `[1,3,40]` |
| | ch02 生成与基准 | 贪心/采样、确定性、计时 | `model_lab.py benchmark` | 5 次耗时可复现且报告完整 |
| | ch03 HTTP 服务 | FastAPI 契约、`/health` 与 `/generate` | `serve.py` | 两接口实测返回 `ready`/文本与 `latency_ms` |
| | ch04 流式与并发 | SSE、并发、背压、断连取消 | `serve.py` + `pressure_lab.py` | 普通请求 16/16、SSE 4/4 且都以 `[DONE]` 结束 |
| | ch05 显存预算 | 权重/KV/激活分开算、24GB 假设、无 GPU 降级 | `memory_budget.py` | 7B BF16 seq=512 得 16.60 GiB |
| | ch06 量化入门 | CPU int8 动态量化的误差与代价 | `quant_lab.py` | 记录 FP32/int8 耗时与 logit 误差 |
| **2 微调原理与最小实现** | ch07 模型结构 | config 如何决定参数量、显存预算起点 | `model_lab.py prepare/inspect` | 手算参数量与 inspect 报告对得上 |
| | ch08 LoRA | 低秩增量 A·B、rank/alpha、可训练参数占比 | `train_lora.py` | loss 逐 step 下降、trainable 2,048/89,408 |
| | ch09 QLoRA | 4bit 基座 + LoRA、NF4/双量化概念 | `qlora_preflight.py` | 结构验证通过（4bit 训练未验证） |
| | ch10 训练循环 | 交叉熵、teacher forcing、梯度累积、顺序采样 | `train_lora.py` | 4 步 loss 序列可复现 |
| | ch11 GPU 门槛 | CUDA/驱动/显存/bitsandbytes 就绪检查 | `gpu_lab.py` | 明确报告 CUDA 不可用（本机） |
| **3 微调实战** | ch12 SFT 数据 | schema、去重、train/valid 泄漏检查 | `data_lab.py` | 12 train / 4 valid，检查全 passed |
| | ch13 评估 | exact match、char F1、与基座对照 | `eval_chat.py` | 留出集 EM 0/8→3/8、F1 0.3012→0.6476 |
| | ch14 合并与导出 | 合并 LoRA、独立加载、GGUF 面包（未验证） | `merge_lora.py` | merged 可独立加载、参数量一致 |
| | ch15 回灌服务 | merged + chat template、如何确认在用新权重 | `serve.py --chat-template` | `/health` 为 `ready`，同一问题对比基座输出 |
| **4 部署进阶** | ch16 框架选型 | llama.cpp/Ollama、vLLM、SGLang、TGI 分工与取舍 | 无（全章未验证） | 能按场景选出框架并说清理由 |
| | ch17 压测与显存 | 吞吐/延迟/显存三角、P50/P95、KV 随并发增长 | `pressure_lab.py` + `memory_budget.py` | 用实测数据决定 batch 与序列长度 |
| | ch18 量化部署 | int8 动态到 4bit/8bit 权重部署、精度验收 | `quant_lab.py` | 记录 logit 误差；GPU 4bit 部分未验证 |
| **5 云端实验** | ch19 云端额度 | 三家个人免费额度、计算时换算、选型与退场 | 只读页面核对 | 对照表每行带来源与查询日期 |
| **6 综合项目** | ch20 接回 RAG | hash/语义检索、上下文注入、端到端问答 | `rag_bridge.py` | 检索命中 visible 条目、答案引用了上下文 |
| | ch21 综合验收 | 全链路闭环 + 上下文消融归因 | `context_ablation.py` | 无上下文/有上下文对照能区分归因 |

## 前置条件与硬件假设

前置：Python 函数/类、虚拟环境、基础线性代数、神经网络损失函数、HTTP GET/POST。不会的内容会在对应章节补。

**默认设计目标：单卡 24GB 显存 + 16GB 内存。** 本机实际为 RTX 4060 Laptop 8GB、15.24GB 内存，且 PyTorch 是 CPU 构建，因此主链路按 CPU 验证；GPU/QLoRA 不冒充已跑通。

| 场景 | 24GB 显存预算（教学估算） | 建议 |
|---|---|---|
| 1.5B 模型 BF16 推理 | 权重约 3GiB + KV/激活/工作区 | 适合云端实验 |
| 7B 模型 BF16 推理 | 权重约 13–14GiB + KV/激活 | 序列从 512 开始实测峰值 |
| 7B LoRA SFT | 冻结权重约 13–14GiB + 激活/优化器 | 小 batch、梯度检查点、短序列 |
| 7B QLoRA SFT | 4bit 权重约 3.5–5GiB + 激活/优化器 | 24GB 的推荐路径 |
| 7B 全参数 SFT | 权重 + 梯度 + Adam 状态，通常超过 24GB | 不作为本教程默认 |

估算不是实测：权重、KV 与激活精度分开假设，4bit 权重不把 KV/激活也变成 4bit。用 `labs/scripts/memory_budget.py` 自己算，再用 `torch.cuda.max_memory_allocated` 校准。

## 环境准备

整个仓库共用**仓库根的一份 `.venv`**（`extensions/rag/` 也用它，不再另建）：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r labs\requirements.txt
```

可选：RAG 拓展模块的额外依赖与测试依赖：

```powershell
.\.venv\Scripts\python.exe -m pip install -r extensions\rag\requirements.txt
```

Windows 上如果 `python -m venv` 不可用，可以用 `uv venv` 建环境，再用 `uv pip install --python .\.venv\Scripts\python.exe -r labs\requirements.txt` 装依赖。

## 最快 30 分钟上手路径

只看不做没意义，下面这条路能在半小时内把「推理 → 服务 → 微调 → 合并」跑一遍（全部 CPU，模型是 87K 参数的微型 Llama，只验证计算链路）：

```powershell
# 1) 环境自检（约 5 秒）
cd labs
.\.venv\Scripts\python.exe scripts\environment_probe.py --json .runs\environment.json

# 2) 造一个微型模型并看一眼（约 10 秒）
.\.venv\Scripts\python.exe scripts\model_lab.py prepare
.\.venv\Scripts\python.exe scripts\model_lab.py inspect

# 3) 起 HTTP 服务（另开一个终端，保持运行）
.\.venv\Scripts\python.exe scripts\serve.py --model .runtime\models\tiny-llama-merged --port 8010

# 4) 服务跑起来后，回到第一个终端调它
Invoke-RestMethod http://127.0.0.1:8010/health
```

想一次跑完所有环节（含数据校验、LoRA、评估、合并、量化、QLoRA 预检、RAG 接线与压测）：

```powershell
cd labs
.\run_smoke.ps1
```

看到 `SMOKE_OK SkipRag=False` 就成功了。完整对照见 `docs/验证报告.md`。

## 没有 GPU 的降级路径

1. 用自带的 87K 参数微型模型跑 prepare → inspect → generate → LoRA → merge → serve，验证整条计算链路。
2. 用 `quant_lab.py` 做 CPU int8 动态量化，观察误差与延迟；**不把结果当 GPU 结论**。
3. QLoRA 只做 `qlora_preflight.py` 结构检查；要真做 4bit 训练就上云（见 `docs/云端免费额度对照.md`）。
4. RAG 用 `rag_bridge.py --mode hash` 验证接线；真实语义检索用 `--mode semantic` 并确保本机 Ollama 已就绪。

## RAG 拓展模块

`extensions/rag/` 是自持的拓展模块：自己的 `app.py`/`rag.py`/`web/`/`demo/`/`tests/`。它不依赖 `labs/`，但共用仓库根的 `.venv`。

```powershell
cd extensions\rag
.\run.ps1 -Action serve     # 起服务，浏览器打开 http://127.0.0.1:7860
```

需要本机已装并启动 Ollama，且已拉取 `qwen3:0.6b` 与 `qwen3-embedding:0.6b`。细节见 `extensions/rag/README.md`。

## 文档索引

| 文档 | 一句话 |
|---|---|
| `docs/验证报告.md` | 所有实测项的命令与真实输出，以及仍未验证项的清单 |
| `docs/学习计划-16周.md` | 按周推进的节奏表，含缓冲周与复盘点 |
| `docs/GPU分阶段安装.md` | 有 GPU 时如何分阶段装 CUDA/bitsandbytes（本机未验证） |
| `docs/云端免费额度对照.md` | 阿里云/魔搭/华为云的个人免费额度对照，带来源与查询日 |
| `docs/待你确认.md` | 需要你拍板的选择与当前默认值 |
| `docs/教程风格参考与对齐.md` | 写作模板的参考来源，以及本项目只借鉴风格的边界 |
| `docs/answers/` | 早期 16 章的自测题参考答案与评分点 |

## 验证分级

全仓库只用三种状态，不把一种说成另一种：

- **本机已验证**：真实运行通过，输出写进了 `docs/验证报告.md`。
- **结构验证**：配置/接口/形状检查通过，但完整运行未做（例如 QLoRA）。
- **未验证**：只有可运行代码或说明，没有跑过。GPU、4bit、serving 框架实测都在这一档。

## 术语表

| 术语 | 一句话解释 |
|---|---|
| Inference | 用已训练模型做前向计算并生成输出 |
| Logits | 输出层未归一化分数，经 softmax 得到概率 |
| KV Cache | 自回归推理缓存历史 Key/Value，避免重复计算 |
| Quantization | 用更低比特表示权重/激活，降低显存与带宽 |
| LoRA | 冻结基座，只训练低秩增量矩阵 |
| QLoRA | 量化基座 + LoRA 微调 |
| SFT | 监督微调，用输入-目标样本训练 |
| TTFT | 首 token 延迟 |
| VRAM | GPU 显存 |
| RAG | 先检索外部上下文，再让模型基于上下文回答 |
| Exact Match | 生成文本与目标完全相等的比例 |
| 结构验证 | 只验证配置、形状或调用结构，不冒充完整训练 |

## 诚实边界

- 微型模型是随机初始化，只验证计算链路；生成内容没有语言质量意义。
- 已下载并真实微调 Qwen2.5-0.5B-Instruct；未下载数 GB 以上大模型。未运行 GPU、bitsandbytes 4bit、SGLang/vLLM。
- 评估指标只说明「给定上下文时的复述改善」，不代表模型学到了知识。
- 前端界面已在真实浏览器里验证过渲染与一次完整问答（检索 82ms / 生成 296ms / 总计 515ms，控制台 0 报错）；但前端跑的是 Ollama 里的 `qwen3:0.6b`，**不是**教程侧微调出的 adapter——把 adapter 接进前端需要额外的 GGUF 烘焙与 `ollama create`，这一步未做。

## License

[MIT](LICENSE) © 2026 huang-yi-dae

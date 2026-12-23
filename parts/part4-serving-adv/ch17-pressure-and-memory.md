# 第 17 章 并发压测与显存吞吐取舍：用数据决定服务形态

> **验证边界**：本章压测数据与显存估算**本机已验证**——全部来自 `pressure_lab.py` 与 `memory_budget.py` 的真实运行。但验证环境是 **CPU 单机功能验证与教学估算**，不是 GPU 实测，不能直接用于生产容量规划。

第 04 章跑通了流式与并发，但留下一个关键问题：**压测数据怎么读？读出来之后怎么用？** 本章把第 04 章的压测输出和第 05 章的显存估算放在一起，讲清楚吞吐、延迟、显存三者的三角关系，以及如何用这些数据决定 batch、序列长度和服务形态。

## 1. 本章目标

本章结束后，你应能做到：

- 解释吞吐（throughput）、单请求延迟（latency）、显存占用三者的关系。
- 读 `pressure_lab.py` 输出的 P50/P95，说明它们各代表什么、为什么比平均值更有信息量。
- 解释全局锁带来的排队效应，以及它属于「背压」还是「故障」。
- 用 `memory_budget.py` 估算 KV cache 随并发增长的量级，并与压测实测对上。
- 区分「教学估算」与「生产容量规划」，知道本章数据的边界在哪里。

## 2. 原理讲解

### 2.1 三角关系：吞吐、延迟、显存

这是本章的核心图景。三者不能同时最优，必须取舍：

- **吞吐（throughput）**：单位时间完成的请求数。提升吞吐通常需要增加并发（batch），但并发增加会提升显存占用。
- **延迟（latency）**：单个请求从发到收的耗时。降低延迟通常需要减少排队，但减少排队意味着并发降低、吞吐下降。
- **显存占用**：包括权重（固定）、KV cache（随 batch 和序列长度增长）、激活（随 batch 增长）。显存是硬约束，超了就 OOM。

**权衡逻辑**：

1. 如果显存充裕，可以增加并发提升吞吐，代价是单请求延迟可能上升（排队增加）。
2. 如果延迟敏感，需要限制并发或使用连续批处理，代价是吞吐可能下降。
3. 如果显存紧张，需要限制 batch 或序列长度，代价是吞吐下降。

### 2.2 P50/P95：比平均值更有信息量

假设有 10 个请求的延迟（ms）：[100, 100, 100, 100, 100, 100, 100, 100, 100, 1000]

- **平均值**：200 ms
- **P50（中位数）**：100 ms
- **P95**：100 ms（排序后位于 95% 位置的值）

平均值被一个异常值拉高，但 P50 和 P95 揭示了真相：90% 的请求在 100ms 内完成，只有 10% 是异常。这就是为什么监控系统中 P50/P95 是标准指标——它们更能反映「典型体验」和「尾部体验」。

**P50**：典型用户体验。如果 P50 = 200ms，意味着一半的请求在 200ms 内完成。

**P95**：尾部用户体验。如果 P95 = 350ms，意味着 95% 的请求在 350ms 内完成，剩下 5% 可能更慢。尾部延迟往往由排队、GC、锁竞争等因素导致。

### 2.3 全局锁与排队：背压还是故障？

`serve.py` 用 `threading.Lock` 保证推理串行。当多个请求并发到达时：

1. 第一个请求拿锁，开始推理。
2. 第二个请求等锁，开始排队。
3. 第二个请求的延迟 = 等待时间 + 自己的推理时间。

**这是背压还是故障？**

- **背压（backpressure）**：系统通过排队将上游压力传导给下游，而不是无限堆积内存。这是保护机制。
- **故障**：如果排队时间远超推理时间，且系统无法恢复，则属于故障。

本机的实测数据可以回答这个问题：

- 空闲基线：4-token 推理耗时 74.24ms
- 断连后的跟随请求：901.22ms

差距 12x。这不是背压保护，而是**锁未释放**——前一个请求断连后，后台线程继续占着锁完成推理。这是第 04 章协作式取消要解决的问题。

开启 `LLM_SERVE_CANCEL_ON_DISCONNECT=1` 后：

- 基线：45.03ms
- 跟随请求：31.63ms
- 下降约 96.5%

现在延迟回归正常范围，这才是「合理的背压」——请求排队，但不会无限堆积。

### 2.4 KV cache 随并发增长的量级估算

KV cache 的公式（来自 `memory_budget.py`）：

```
kv_gib = 2 × layers × kv_heads × head_dim × seq × batch × kv_bytes / 2^30
```

以 7B 模型为例（layers=32, kv_heads=8, head_dim=128, kv_bytes=2）：

| 序列长度 | batch=1 | batch=4 | batch=8 |
|----------|---------|---------|---------|
| 512 | 0.19 GiB | 0.76 GiB | 1.52 GiB |
| 2048 | 0.76 GiB | 3.05 GiB | 6.10 GiB |
| 4096 | 1.52 GiB | 6.10 GiB | 12.20 GiB |

**结论**：KV cache 随 batch 和 seq 线性增长。长序列 + 高并发是显存杀手。

### 2.5 估算与实测的对齐

`memory_budget.py` 给出的是一阶估算，`pressure_lab.py` 给出的是实测延迟。两者对齐的方式：

1. **估算显存上限**：用 `memory_budget.py` 计算给定配置的总显存占用，确保不超 VRAM。
2. **实测延迟分布**：用 `pressure_lab.py` 在该配置下压测，得到 P50/P95。
3. **迭代调整**：如果延迟过高（排队严重），减少并发；如果显存有余，增加并发。

**注意**：本机的实测是 CPU 环境，延迟数据不能直接外推到 GPU。但方法论通用：先估算显存，再实测延迟，最后迭代。

## 3. 动手实验

### 3.1 压测：普通请求与 SSE

打开 PowerShell，从仓库根目录进入 labs：

```powershell
cd labs
..\.venv\Scripts\python.exe scripts\pressure_lab.py --clients 4 --requests 4 --stream-clients 2 --stream-requests 2 --max-new-tokens 8 --cancel-tokens 256
```

- **当前目录**：仓库根下的 `labs`
- **解释器**：仓库根的 `.venv`（相对写法 `..\.venv\Scripts\python.exe`）
- **依赖文件**：`labs\requirements.txt`
- **产物**：不写文件，直接打印 JSON 到标准输出

### 3.2 显存估算：三组配置

```powershell
cd labs
..\.venv\Scripts\python.exe scripts\memory_budget.py --params-b 7 --bytes 2 --kv-bytes 2 --activation-bytes 2 --layers 32 --kv-heads 8 --head-dim 128 --hidden-size 4096 --seq 512 --vram 24
```

```powershell
cd labs
..\.venv\Scripts\python.exe scripts\memory_budget.py --params-b 7 --bytes 0.5 --kv-bytes 2 --activation-bytes 2 --layers 32 --kv-heads 8 --head-dim 128 --hidden-size 4096 --seq 512 --vram 24 --lora-trainable 4000000
```

```powershell
cd labs
..\.venv\Scripts\python.exe scripts\memory_budget.py --params-b 7 --bytes 0.5 --kv-bytes 2 --activation-bytes 2 --layers 32 --kv-heads 8 --head-dim 128 --hidden-size 4096 --seq 2048 --vram 24 --lora-trainable 4000000
```

### 3.3 对照：断连与协作式取消

先以默认配置启动服务（终端 A）：

```powershell
cd labs
..\.venv\Scripts\python.exe scripts\serve.py --model .runtime\models\tiny-llama-merged --port 8010
```

运行压测（终端 B），记录断连后的跟随请求延迟。

然后开启协作式取消（终端 A）：

```powershell
cd labs
$env:LLM_SERVE_CANCEL_ON_DISCONNECT="1"
..\.venv\Scripts\python.exe scripts\serve.py --model .runtime\models\tiny-llama-merged --port 8010
```

再次运行压测（终端 B），对比延迟变化。

## 4. 预期输出

### 压测输出（本机实测记录）

**普通请求**：16/16 成功
- P50：196.33ms
- P95：353.23ms

**SSE 流式**：4/4 成功，且都以 `[DONE]` 结束

**断连测试**：
- 空闲 4-token 基线：74.24ms
- 断连后跟随请求：901.22ms

**开启协作式取消后**：
- 基线：45.03ms
- 跟随请求：31.63ms
- 下降约 96.5%
- 普通请求仍 16/16 成功

### 显存估算输出（本机实测记录）

**7B BF16 seq=512**：
```json
{
  "weights_gib": 13.01,
  "kv_gib": 0.19,
  "activation_approx_gib": 3.40,
  "workspace_gib": 2.0,
  "total_gib": 16.60,
  "headroom_gib": 7.40
}
```

**7B 4bit + 400 万 LoRA seq=512**：
```json
{
  "weights_gib": 3.25,
  "kv_gib": 0.19,
  "activation_approx_gib": 3.40,
  "workspace_gib": 2.0,
  "lora_optimizer_gib": 0.07,
  "total_gib": 6.90,
  "headroom_gib": 17.10
}
```

**7B 4bit + 400 万 LoRA seq=2048**：
```json
{
  "weights_gib": 3.25,
  "kv_gib": 0.76,
  "activation_approx_gib": 13.65,
  "workspace_gib": 2.0,
  "lora_optimizer_gib": 0.07,
  "total_gib": 11.58,
  "headroom_gib": 12.42
}
```

### 数据解读

1. **BF16 权重占用是 4bit 的 4x**：13.01 GiB vs 3.25 GiB。
2. **KV cache 随序列长度线性增长**：seq=512 时 0.19 GiB，seq=2048 时 0.76 GiB（4x）。
3. **激活随序列长度线性增长**：seq=512 时 3.40 GiB，seq=2048 时 13.65 GiB（4x）。
4. **LoRA 优化器状态很小**：400 万参数仅 0.07 GiB。

## 5. 验收标准与常见坑

### 验收标准

- [ ] 能解释 P50/P95 的含义，以及为什么比平均值更有信息量。
- [ ] 能解释全局锁带来的排队效应，以及它属于背压还是故障。
- [ ] 能用 `memory_budget.py` 跑出三组配置的显存估算。
- [ ] 能说明 KV cache 随 batch 和 seq 增长的量级。
- [ ] 能区分「教学估算」与「生产容量规划」。
- [ ] 能解释协作式取消为什么能把延迟下降 96.5%。

### 常见坑

1. **把 P50 当作「所有请求的体验」**
   - 症状：只看 P50，忽略 P95。
   - 原因：P50 是中位数，不反映尾部。
   - 解法：同时看 P50 和 P95，尾部延迟往往是用户投诉的来源。

2. **把教学估算当作生产规划**
   - 症状：直接用 16.60 GiB 作为 7B BF16 的显存需求。
   - 原因：估算是教学一阶近似，真实峰值取决于实现细节。
   - 解法：在目标环境用 `torch.cuda.max_memory_allocated()` 校准。

3. **忽略排队时间**
   - 症状：只看推理时间，忽略锁等待。
   - 原因：压测输出的 `latency_ms` 包含排队时间。
   - 解法：区分「推理时间」与「端到端延迟」，后者包含排队。

4. **混淆权重显存与总显存**
   - 症状：说「7B 模型需要 14GB 显存」。
   - 原因：只算了权重，忽略 KV、激活、workspace。
   - 解法：用 `memory_budget.py` 算总占用，或区分「权重显存」与「总显存」。

5. **以为 4bit 量化省所有显存**
   - 症状：以为 4bit 后显存降到 1/8。
   - 原因：4bit 只压了权重，KV 和激活仍以 2 字节保存。
   - 解法：分开设置 `--bytes`、`--kv-bytes`、`--activation-bytes`。

# 第 02 章 生成与基准：把「感觉很快」变成一条记录

> **验证边界**：贪心 `generate` 与 `benchmark --runs 5` **本机已验证**（CPU、微型随机模型）；采样解码、GPU 延迟、服务端并发吞吐**未验证**。

第 01 章证明了「能生成」，但只跑了一次，也没有计时。实际工程里更常见的问题不是「生成不出来」，而是「说不清它有多快」：同一句输入，早上 70ms、下午 140ms，到底是谁变了？**benchmark（基准测试）** 就是固定输入、设备、生成长度、重复次数，把每一次的结果都留下，让「快慢」变成一个带条件的句子。

本章只做两件事：先用两次相同调用证明贪心解码是确定的，再用 5 次重复测出耗时序列。这里测的是**当前进程内的一次生成调用**，不包含 HTTP、排队、批处理与网络——第 03 章把模型包成服务后会重新定义一次延迟。

## 1. 本章目标

本章结束后，你应能做到：

- 用两次相同参数的 `generate` 得到逐字相同的文本，并说明这是因为 `do_sample=False`。
- 运行 `benchmark --runs 5 --max-new-tokens 4`，同时报出 `runs_ms` 的 5 个值与 `mean_ms`。
- 解释为什么 `mean_ms` 高于 5 次里的中位数，并把原因归到第 1 次的冷启动。
- 明确写出这条基准的计时边界：含什么、不含什么。
- 指出本章数字不能外推成「大模型性能」或「服务并发能力」。

## 2. 原理讲解

### 2.1 解码策略：贪心与采样

模型每步输出的是一整排 **logits**（每个词表候选的原始分数）。把它变成下一个 token 有两种常见做法：

- **贪心（greedy）解码**：直接取分数最高的那个 token，`do_sample=False`。输入相同、权重相同、设备相同，结果就逐字相同。
- **采样（sampling）解码**：按概率分布抽一个，`do_sample=True`，通常配合 **temperature**（温度，用来压平或锐化分布）等参数。同一输入多次运行会得到不同文本。

本章的实验只走贪心路径：`model_lab.py` 的 `generate` 与 `benchmark` 都把 `do_sample=False` 写死在调用里，命令行**没有**暴露 `temperature` 或 `top_p`。所以「采样有多慢、温度怎么影响输出」在本章是**未验证**的，不能靠推测补上。`serve.py` 的 `temperature` 字段是第 03 章的话题，不要和这里混在一起。

### 2.2 「生成一次」到底包含哪些步骤

一次 `generate` 调用内部是循环：编码的 `input_ids` 送进模型 → 取最后位置的 logits → `argmax` 得到新 token → 拼回输入 → 重复，直到达到 `max_new_tokens`。因此 **`max_new_tokens` 基本决定了前向次数**，它越大越慢，跨实验比较时必须保持一致。

`benchmark` 的实现顺序值得注意：tokenizer 编码在循环**之前**做一次，循环里只有 `model.generate(...)`，外面套 `torch.no_grad()`，用 `time.perf_counter()` 记毫秒。这带来两个直接结论：

1. **编码不计入**每次耗时（只算一次，落在循环外）。
2. **权重加载不计入**：`load()` 在计时之前完成，所以你在输出里看到的百毫秒级数字，不包含模型从磁盘读起来的时间。

计时用 `time.perf_counter()` 而不是低精度时钟，是因为 Windows 上某些时钟粒度可到十几毫秒，会把短调用量化成几个固定台阶，让 5 次测量看起来像 3 个值。

### 2.3 为什么要看 5 次，而不是 1 次

单次耗时同时受三件事影响：冷启动（首次触发的惰性初始化与内存分配）、系统负载（浏览器、杀毒、后台更新）、以及测量本身的抖动。只报一次，等于把这三件事的结果当成模型属性。

重复测量后，至少要看三个数：

- **`runs_ms`**：每一次的原始值，用来发现异常（比如第一次明显偏高）。
- **`mean_ms`**：均值，会被极端值拉高，适合对外报「平均」。
- **中位数**（需要自己从 `runs_ms` 算）：对冷启动更钝感，适合判断「稳定状态大约多快」。

本机这次的 `runs_ms` 是 `[143.35, 117.74, 70.28, 83.04, 71.51]`，均值 `97.18`，中位数 `83.04`。均值和稳态差了约 14ms，差额几乎全来自第 1 次——这就是「只报均值会误导」的具体样子。

### 2.4 这条基准测的是什么、不是什么

- **是**：当前进程、当前微型模型、当前 CPU 上，`max_new_tokens=4` 的一次 `model.generate` 调用耗时。
- **不是**：服务端吞吐（QPS）、并发能力、首 token 延迟（TTFT）、网络往返、真实大模型的速度。
- **也不能**：拿 87,360 参数的随机模型去推断 7B 模型的耗时。参数差四个数量级，瓶颈也会变（小模型卡在 Python 调用开销，大模型卡在算力与显存带宽）。

### 2.5 关键取舍

- **`max_new_tokens`**：本章固定 4，只为让 5 次测量在几秒内跑完；改大就要同步改结论里的「4 tokens」。
- **`runs`**：本章用 5。多于 3 次才能看出冷启动的形状，代价是总时长线性增加。
- **`--device`**：本机固定 `cpu`（第 00 章 `cuda_available=false`）；GPU 延迟未验证。
- **`--adapter`**：只有在确实存在 adapter 目录时才有意义；本章不使用，传了就要对结果负责。

## 3. 动手实验

工作目录是仓库根下的 `labs`，解释器是上一级的 `.venv`。前置条件：第 01 章的 `.runtime\models\tiny-llama` 已生成。

### 步骤 1：进入 labs

```powershell
cd labs
Test-Path .runtime\models\tiny-llama
```

应为 `True`；否则先跑第 01 章的 `prepare`。

### 步骤 2：同一参数跑两次，验证确定性

```powershell
..\.venv\Scripts\python.exe scripts\model_lab.py generate --text "user: hello" --max-new-tokens 8
..\.venv\Scripts\python.exe scripts\model_lab.py generate --text "user: hello" --max-new-tokens 8
```

两条命令之间不要改任何参数。两次输出必须逐字相同；如果不同，说明有采样或随机种子在起作用，那就不能拿它做基准。

### 步骤 3：把生成长度改小，看新增 token 数

```powershell
..\.venv\Scripts\python.exe scripts\model_lab.py generate --max-new-tokens 4
```

对比步骤 2 的 8 token 输出：前半段一致，后面少 4 个词。这也顺便验证了「`max_new_tokens` 控制的是新增长度，不是总长度」。

### 步骤 4：跑 5 次基准

```powershell
..\.venv\Scripts\python.exe scripts\model_lab.py benchmark --runs 5 --max-new-tokens 4
```

输出一个 JSON，含 `runs_ms`、`mean_ms`、`device`。这一步只打印、不落盘。

### 步骤 5：再跑一次，观察波动

```powershell
..\.venv\Scripts\python.exe scripts\model_lab.py benchmark --runs 5 --max-new-tokens 4
```

两次的 `mean_ms` 一般**不会**相等。这不是脚本不稳定，而是基准的固有属性：不同话、不同后台负载。把两次结果都记下来，比留一个「漂亮数字」有用。

### 步骤 6：自己算中位数

```powershell
$r = '{"runs_ms":[143.35,117.74,70.28,83.04,71.51]}' | ConvertFrom-Json
($r.runs_ms | Sort-Object)[2]
```

把你自己那次的 5 个数替换进去，得到中位数，和 `mean_ms` 对比。这是本章唯一的「分析动作」。

## 4. 预期输出

步骤 2（两次完全一致，本机真实输出）：

```text
user : hello server server server server server service lora service
```

步骤 3：

```text
user : hello server server server server
```

步骤 4：

```json
{
  "runs_ms": [
    143.35,
    117.74,
    70.28,
    83.04,
    71.51
  ],
  "mean_ms": 97.18,
  "device": "cpu"
}
```

逐项对照：

- 步骤 2 两次文本**逐字相同**，证明 `do_sample=False` 下的确定性。
- 步骤 3 只多出 **4** 个 token（`server server server server`），比 8 token 版本短。
- `runs_ms` 有 **5** 个数值，第 1 个（`143.35`）明显高于后面的 `70.28`、`71.51`，是冷启动。
- `mean_ms` 为 **`97.18`**，中位数为 **`83.04`**：均值被首次拉高。
- `device` 为 **`cpu`**。

### 关于历史数字的说明

本机更早一次记录是「5 次生成均值 **23.78ms**（CPU、微型随机模型、4 tokens）」。与本次的 `97.18ms` 相差约 4 倍，配置相同、机器相同，差异来自运行时状态与后台负载。这两个数不能互相覆盖，也不能证明某个版本「更快」——它恰好证明 2.3 的结论：**不注明条件与重复次数的耗时数字没有意义**。

## 5. 验收标准与常见坑

### 验收标准

- [ ] 步骤 2 的两次 `generate` 输出逐字相同。
- [ ] 步骤 3 的输出比 8 token 版本恰好少 4 个词，且前缀一致。
- [ ] `benchmark --runs 5 --max-new-tokens 4` 输出 5 个 `runs_ms` 与 1 个 `mean_ms`，`device` 为 `cpu`。
- [ ] 能自己算出中位数，并说清 `mean_ms` 为什么偏高。
- [ ] 能列出这条基准至少 3 个不包含的开销（HTTP、排队、并发批处理等）。
- [ ] 能说出为什么不能把 87,360 参数模型的耗时外推到大模型或服务吞吐。

### 常见坑

| 症状 | 原因 | 解法 |
| --- | --- | --- |
| 两次 `generate` 输出不一致 | 改过 `--text` / `--max-new-tokens`，或模型被重新 `prepare` | 固定全部参数与模型目录；本章路径不支持采样，输出必须一致 |
| 5 次里第 1 次高出一倍 | 冷启动（惰性初始化、内存分配、系统缓存未热） | 保留原始 `runs_ms`，同时报中位数；不要只报均值也不要删掉第 1 次 |
| 两次 `benchmark` 的 `mean_ms` 差很多 | 后台负载、系统调度 | 同机同参数多跑几次，记录区间而不是单点 |
| 想加 `--temperature` 做采样对比 | 脚本没有这个参数 | 本章采样路径**未验证**；要测采样得改脚本并重新验收 |
| 把 `mean_ms` 当成「服务延迟」对外报 | 计时只覆盖进程内 `model.generate` | 明确标注：不含 HTTP、排队、网络、并发 |
| 用 4 token 和 8 token 的结果直接比较 | `max_new_tokens` 不同，前向次数不同 | 比较前先对齐生成长度、设备、模型目录与 runs |

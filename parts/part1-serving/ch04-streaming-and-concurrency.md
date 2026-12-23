# 第 04 章 流式与并发：SSE 能运行，但不要过度宣称

> **验证边界**：**本机已验证** —— SSE 单请求与压测、并发成功数与 P50/P95、断连跟随延迟、开启协作式取消前后的对比、4 项门禁单元测试。**未验证** —— 浏览器真实渲染时延、生产级取消语义、容量规划、鉴权与公网部署。

第 03 章的一次请求对应一次完整响应：客户端只能干等，直到生成结束才拿到全部文本。要让结果边生成边到达，需要换一种响应方式。本章用 SSE（Server-Sent Events），一种让服务端在一条长连接上持续推送文本事件的 Web 协议。

但要先把话说清楚：**流式改变的是结果到达客户端的方式，不自动改变模型的执行顺序，也不保证总耗时下降**。所以本章把验收拆成三层——功能是否通、并发是否排队、断连后后台计算是否真的停了——每一层单独取证，不互相代替。第 05 章再回头算显存。

## 1. 本章目标

本章结束后，你应能做到：

- 解释 SSE 事件流的格式：`data:` 前缀、JSON 载荷、`[DONE]` 结束哨兵。
- 请求 `/generate/stream` 并确认响应头、事件数量与结束标记。
- 读 `pressure_lab.py` 输出的成功数、吞吐与 P50/P95，说明它们各代表什么。
- 解释为什么并发请求会在全局锁处串行，以及这属于背压还是故障。
- 对比断连前后的跟随延迟，说明「客户端关连接」与「后台计算被取消」的区别。

## 2. 原理讲解

### 2.1 SSE 的事件边界

先把三个术语立住：

- **SSE（Server-Sent Events）**：服务端通过持续连接向客户端推送文本事件的协议。响应的 `Content-Type` 是 `text/event-stream`，不是 `application/json`。
- **事件边界**：每个事件以空行结束，数据行以 `data: ` 开头。客户端必须按这个边界切分，**不能把整段响应当成一个 JSON 来解析**。
- **`[DONE]` 结束哨兵**：本服务在所有文本事件之后发一条 `data: [DONE]`，用来宣告流正常结束。它不是模型生成的文本，是协议约定。

一个 `max_new_tokens=4` 的请求，本机实测会返回若干条 `data: {"text": "..."}` 事件，最后一条是 `data: [DONE]`。事件数量不等于 token 数量——第一条可能是空字符串。

### 2.2 服务端怎么产生事件

`/generate/stream` 的实现分三步：

1. 创建 `TextIteratorStreamer`，它是 Transformers 提供的迭代器，把生成过程中产生的文本块吐出来，`skip_prompt=True` 表示只返回新生成的部分、不回显输入。
2. 把 `model.generate(..., streamer=...)` 放进一个**后台线程**执行。这样事件生成器可以在读取文本的同时，让生成继续跑。
3. 事件生成器从 streamer 逐块读，包装成 `data: {"text": ...}` 发出，最后发 `data: [DONE]`。

用后台线程是取舍：好处是事件生成不会把生成阻塞死；代价是异常处理、锁等待与断连清理都变复杂——这一章踩的坑基本都来自这里。

### 2.3 并发与背压

**并发**指多个请求同时到达；**吞吐**指单位时间完成的请求数；**P50/P95** 指把所有成功请求的延迟排序后，位于 50% 与 95% 位置的值，用来描述「典型」与「尾部」体验，比平均值更能暴露排队。

本服务的普通 `/generate` 与流式 `/generate/stream` **共用同一把 `threading.Lock`**。因此：

- 请求在锁上排队，实际推理仍然串行。
- 先到的请求先拿锁，后到的等待，延迟被拉长——这就是**背压**的一种表现：上游压力通过排队传导成延迟上升，而不是无限堆积内存。
- 锁等待的时间**算在客户端观察到的延迟里**，但不算在服务端返回的 `latency_ms` 里（见第 03 章 2.5 节）。

所以：**「有流式代码」不等于「支持高并发」**。功能、并发、取消是三件独立的事，必须分别验收。

### 2.4 断连与协作式取消

客户端读完几个事件就把连接关掉，服务端会怎样？这里有两个完全不同的概念：

- **断连（disconnect）**：TCP 连接被客户端关闭，是**网络事实**。
- **取消（cancel）**：让正在跑的 `model.generate` 提前停止，是**计算事实**。

默认实现里两者没有关联：客户端断开后，后台线程会继续把 token 生成完，锁继续被它占着，下一个请求只能排队。这就是本机实测中「空闲基线 74.24ms，断连后的跟随请求却要 901.22ms」的原因——**不是服务变慢了，是没人释放锁**。

开启 `LLM_SERVE_CANCEL_ON_DISCONNECT=1` 后，服务端在每个事件之间检查连接是否已断开，断开就设置一个 `threading.Event`，由 `StoppingCriteria` 在下一步停止生成。这叫**协作式取消**：它只在约定的检查点生效，不是抢占式的，也不是生产级保证。

开关状态会出现在 `/health` 的 `cancel_on_disconnect` 字段里，压测脚本据此判断开关是否真的生效——**不能只看命令行设了环境变量**。

## 3. 动手实验

### 3.1 启动服务（终端 A，默认行为）

打开 PowerShell，从仓库根目录进入 labs：

```powershell
cd labs
..\.venv\Scripts\python.exe scripts\serve.py --model .runtime\models\tiny-llama-merged --port 8010
```

- **当前目录**：仓库根下的 `labs`
- **解释器**：仓库根的 `.venv`（相对写法 `..\.venv\Scripts\python.exe`）
- **依赖文件**：`labs\requirements.txt`
- **产物**：本步不产生文件；进程监听 `127.0.0.1:8010`

### 3.2 单次流式请求（终端 B）

```powershell
cd labs
$body = '{"text":"user: hello","max_new_tokens":4}'
$response = Invoke-WebRequest -Uri http://127.0.0.1:8010/generate/stream -Method Post -ContentType 'application/json' -Body $body -TimeoutSec 120
$response.Headers['Content-Type']
$response.Content
```

### 3.3 并发、SSE 与断连压测（终端 B）

```powershell
cd labs
..\.venv\Scripts\python.exe scripts\pressure_lab.py --clients 4 --requests 4 --stream-clients 2 --stream-requests 2 --max-new-tokens 8 --cancel-tokens 256
```

- **产物**：`.runs\pressure.json`（含 health、基线、普通组、SSE 组、断连组与门禁结论）
- 脚本会先请求 `/health` 与一次 4-token 空闲基线，再跑普通组与 SSE 组，最后读取首个 SSE 事件后立即断连，紧跟一次 4-token 请求。

### 3.4 开启协作式取消并复测

终端 A 按 `Ctrl+C` 停止服务，然后：

```powershell
cd labs
$env:LLM_SERVE_CANCEL_ON_DISCONNECT='1'
..\.venv\Scripts\python.exe scripts\serve.py --model .runtime\models\tiny-llama-merged --port 8010
```

另开终端 B，带门禁复测：

```powershell
cd labs
..\.venv\Scripts\python.exe scripts\pressure_lab.py --clients 4 --requests 4 --stream-clients 2 --stream-requests 2 --max-new-tokens 8 --cancel-tokens 256 --expect-cancel --out .runs\pressure-cancel-on.json
```

- **产物**：`.runs\pressure-cancel-on.json`
- 恢复默认行为：停服务，设 `$env:LLM_SERVE_CANCEL_ON_DISCONNECT='0'`（或关掉该终端）再启动。

### 3.5 门禁单元测试

```powershell
cd labs
..\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_pressure_lab.py" -v
```

4 项用例分别覆盖：SSE 缺 `[DONE]` 判失败、`--expect-cancel` 缺健康开关判失败、跟随延迟过高判失败、正常协作式取消判通过。

## 4. 预期输出

### 单次流式请求

响应头 `Content-Type` 为 `text/event-stream; charset=utf-8`，`$response.Content` 形如：

```
data: {"text": ""}

data: {"text": "server "}

data: {"text": "server "}

data: {"text": "server"}

data: [DONE]
```

至少一条文本事件，**最后一条必须是 `data: [DONE]`**。事件数随 token 数变化，不要求固定。

### 默认行为压测（本机实测）

| 指标 | 数值 |
|---|---|
| 普通请求成功 | **16/16**（4 客户端 × 4 次，错误 0） |
| 普通请求 P50 | **196.33ms** |
| 普通请求 P95 | **353.23ms** |
| SSE 请求成功 | **4/4**（2 流式客户端 × 2 次） |
| SSE 结束标记 | 全部以 `data: [DONE]` 结束 |
| 空闲 4-token 基线 | **74.24ms** |
| 断连后的跟随请求 | **901.22ms** |

读法：901.22ms 约为基线 74.24ms 的 **12 倍**，**这不是网络抖动**——客户端在读到首个 SSE 事件后断连，服务端没有取消后台生成，锁一直被占着，跟随请求只能排队。`status` 仍为 `passed`，因为默认模式的门禁只检查成功数与 `[DONE]`，不检查取消。

### 开启 `LLM_SERVE_CANCEL_ON_DISCONNECT=1` 后（本机实测）

| 指标 | 数值 |
|---|---|
| `/health` 的 `cancel_on_disconnect` | `true` |
| 空闲 4-token 基线 | **45.03ms** |
| 断连后的跟随请求 | **31.63ms** |
| 相对默认行为的下降 | **约 96.5%** |
| 普通请求成功 | 仍为 **16/16** |

`--expect-cancel` 的门禁是两条同时成立：`/health` 的健康开关为 `true`，**且**跟随延迟低于 1.5 倍空闲基线（本次为 45.03 × 1.5 = 67.55ms 阈值，实际 31.63ms）。任一条不成立，脚本以非 0 退出。

### 复跑提示：结构稳定，绝对值会漂

上面两张表是**一次完整测量的记录值**，来自 `.runs\pressure-default.json` 与 `.runs\pressure-cancel-on.json`。同一台机器、不同时间复跑，**成功数与结构结论可复现，延迟绝对值不可复现**：本章改写期间复跑一次，普通组仍为 16/16、SSE 组仍为 4/4 且全部以 `[DONE]` 结束、`status` 仍为 `passed`，但空闲基线、P50/P95 与跟随延迟都随系统负载明显变化。

因此引用这些数字时要带上条件（tiny 模型、CPU、单进程、`--max-new-tokens 8`、`--cancel-tokens 256`），并把它当作**量级与结构**的证据，不要当作性能规格。

### 单元测试

```
Ran 4 tests in ...

OK
```

> `..\.venv\Scripts\python.exe -m pytest tests\test_pressure_lab.py -q` 是等价入口，但当前 `.venv` **未安装 pytest**（实测报 `No module named pytest`），因此该命令在本机**未验证**；上面的 `unittest discover` 是已跑通的入口。

## 5. 验收标准与常见坑

### 验收标准

- [ ] 响应头 `Content-Type` 为 `text/event-stream`，至少收到一条 `data: {...}` 文本事件，且最后一条是 `data: [DONE]`。
- [ ] 能读出 `.runs\pressure.json` 的成功数、错误数、吞吐与 P50/P95，并说明各自含义。
- [ ] 能解释普通组与 SSE 组共用全局锁，因此并发请求会排队、推理仍串行。
- [ ] 能对比断连前后的跟随延迟（901.22ms vs 74.24ms），并说明「关连接」不等于「取消计算」。
- [ ] 开启开关后，`/health` 的 `cancel_on_disconnect` 为 `true`，且跟随延迟低于 1.5 倍空闲基线；`--expect-cancel` 退出码为 0。
- [ ] `unittest discover` 报告 4 项用例全部通过。

### 验收边界重申

以上为**本机已验证**：CPU、单进程、单实例、tiny 模型。**未验证**：浏览器真实渲染时延、生产级断连取消语义（协作式取消只在检查点生效）、容量规划与极限并发、鉴权与公网部署、多实例水平扩展。**全局锁仍使活动请求串行**，本章的压测结果不能当作吞吐容量结论。

### 常见坑

| 症状 | 原因 | 解法 |
|---|---|---|
| 用 `Invoke-RestMethod` 解析流式响应报错或拿到一大坨 | 它把整段响应当普通 JSON 读，而 SSE 是按事件边界切分的文本流 | 用 `Invoke-WebRequest` 取原始 `Content`，或用脚本按行读；按 `data: ` 前缀与空行切分 |
| 看到流式代码就宣称「已支持高并发」 | 流式只改变结果到达方式，不改变执行顺序 | 分层验收：功能、并发成功数与 P50/P95、取消语义各自取证 |
| 认为流式一定比非流式总耗时更短 | 流式改善的是首块可见时间，模型仍要生成完同样多的 token | 分别记录首事件时间与总耗时，不要用其中一个代替另一个 |
| 客户端已断开，服务端还在跑，下一个请求卡住 | 默认实现不关联断连与生成，后台线程继续占着全局锁 | 用 `LLM_SERVE_CANCEL_ON_DISCONNECT=1` 开启协作式取消，并用 `--expect-cancel` 验证健康开关与延迟阈值 |
| 设了环境变量但取消没生效 | 开关只在服务进程启动时读取；或 `/health` 显示仍为 `false` | 改环境变量后必须重启服务；以 `/health` 的 `cancel_on_disconnect` 为准，不要以命令行为准 |

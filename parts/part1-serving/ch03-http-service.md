# 第 03 章 HTTP 服务：把模型封装成接口

> **验证边界**：**本机已验证** —— `/health`、`/generate`、非法端口、非法请求体的真实响应。**未验证** —— 鉴权、限流、公网或局域网暴露、多进程部署、容器化、浏览器端调用。

第 02 章的基准测试只能在启动模型的那个进程里调用生成函数。要让别的程序用上这个模型，中间需要一层双方共同遵守的约定：客户端按格式发请求，服务端按格式回响应。这层约定就是 HTTP 服务。本章用 FastAPI 把模型包成两个端点，并把「能不能调通」写成可以逐条核对的验收项。

Part 1 的路线是：先让模型跑起来（第 01 章），再量出它多快（第 02 章），现在给它一个对外的门牌（第 03 章）。第 04 章讨论结果如何一块一块吐出来、多个请求一起来时会怎样，第 05 章回头算显存，第 06 章看量化。**接口能返回结果只是服务化的起点**，不等于高并发，也不等于生产就绪。

## 1. 本章目标

本章结束后，你应能做到：

- 启动一个只绑定回环地址的 FastAPI 服务，并说明为什么默认不绑 `0.0.0.0`。
- 调用 `/health` 与 `/generate`，读懂每个返回字段的含义。
- 用非法端口与非法请求体触发拒绝，并说明是谁在拒绝、依据是什么。
- 解释 `threading.Lock` 在本服务中的作用与代价。
- 说清 `latency_ms` 的计时起止点，以及它不包含哪些时间。

## 2. 原理讲解

### 2.1 端点、方法与回环地址

先把术语立住，后面才好用：

- **端点（endpoint）**：服务暴露的一个具体地址加一种 HTTP 方法，例如 `POST /generate`。客户端只能调用已经暴露的端点。
- **HTTP 方法**：`GET` 用于读取，`POST` 用于提交数据。本章 `/health` 走 `GET`，`/generate` 走 `POST`。
- **JSON**：请求体与响应体的序列化格式，本服务统一用 UTF-8 编码的 JSON。
- **回环地址 `127.0.0.1`**：只有本机能访问的网络接口。服务绑定它，就等于只对自己开放。

`serve.py` 在进程启动时先加载 tokenizer 与模型，再创建 FastAPI 应用，最后用 uvicorn 起在 `127.0.0.1` 上。**模型必须在监听端口之前加载完**，否则客户端会在启动窗口期直接拿到「连接被拒」。

### 2.2 两个端点的契约

契约指「请求必须长什么样、成功回什么、失败回什么」。本服务的契约很薄，但字段是固定的。

`GET /health` 返回就绪信息，本机实测字段：

```json
{"status":"ready","model":".runtime/models/tiny-llama-merged","adapter":null,"device":"cpu","cancel_on_disconnect":false,"chat_template":false}
```

`POST /generate` 接收 `text`、`max_new_tokens`、`temperature`，返回生成文本与服务端计时：

```json
{"text":"server server server server","latency_ms":56.43}
```

`status=ready` 只表示模型已加载、端点可调用，**不表示模型质量可用**。本章的模型是第 01 章创建的随机权重微型 Llama，输出一串 `server` 是正常现象，不是 bug，也不是训练失败。

### 2.3 请求校验：Pydantic 与 422

`GenerateRequest` 是一个 Pydantic 模型，字段约束在进入推理之前生效：

| 字段 | 约束 | 越界结果 |
|---|---|---|
| `text` | 非空，最长 4096 字符 | `422`，`Field required` 或长度错误 |
| `max_new_tokens` | 整数 1–256 | `422`，`Input should be less than or equal to 256` |
| `temperature` | 0.0–2.0 | `422`，范围错误 |

`422 Unprocessable Entity` 表示请求格式不对，**根本没走到推理**。这是刻意设计：把拒绝放在最前面，坏请求不消耗算力，也不会在锁上排队。

`temperature=0` 走贪心解码（每一步直接取分数最高的候选），`>0` 才启用采样。脚本把 `do_sample` 直接绑在 `temperature>0` 上，所以 `temperature=0` 时传给 `generate` 的 `temperature` 参数实际是 `None`。

### 2.4 一把全局锁：简单与排队的取舍

`threading.Lock` 让同一进程内的生成请求互斥执行。取舍很清楚：

- **得到**：实现只有几行，避免多个线程同时进入模型前向，资源争用可控。
- **付出**：并发请求在锁上排队，吞吐上限就是单请求速率。

所以这把锁是**安全约束，不是吞吐优化**。同理，`host=127.0.0.1` 也是安全约束，不是性能优化。本章不声称支持高并发——并发能力的验收在第 04 章。

### 2.5 `latency_ms` 的边界

计时用 `time.perf_counter()`，从 token 化完成、`model.generate` 之前开始，到生成结束、解码之前结束。它**不包含**：客户端网络传输、请求在锁上的排队时间、tokenizer 的序列化开销。因此 `latency_ms` 是「服务端这一次生成花了多久」，不是端到端延迟。

计时器的选择不是随手写的：Windows 上 `time.monotonic()` 的粒度约 15.6ms，会把短耗时量化成 0/15/31ms。所以本仓库一律用 `time.perf_counter()`。

## 3. 动手实验

### 3.1 启动服务（终端 A）

打开 PowerShell，从仓库根目录进入 labs：

```powershell
cd labs
..\.venv\Scripts\python.exe scripts\serve.py --model .runtime\models\tiny-llama-merged --port 8010
```

- **当前目录**：仓库根下的 `labs`
- **解释器**：仓库根的 `.venv`（相对写法 `..\.venv\Scripts\python.exe`）
- **依赖文件**：`labs\requirements.txt`（fastapi 0.151.0、uvicorn 0.54.0、torch 2.6.0+cpu）
- **产物**：本步不产生文件；进程监听 `127.0.0.1:8010`

等到打印 `Uvicorn running on http://127.0.0.1:8010 (Press CTRL+C to quit)` 再进行下一步。

### 3.2 调用两个端点（终端 B）

另开一个 PowerShell。本步只用相对 URL，不依赖目录，但保持一致便于复制：

```powershell
cd labs
Invoke-RestMethod -Uri http://127.0.0.1:8010/health -TimeoutSec 10
```

```powershell
$body = '{"text":"user: hello","max_new_tokens":4}'
Invoke-RestMethod -Uri http://127.0.0.1:8010/generate -Method Post -ContentType 'application/json' -Body $body -TimeoutSec 120
```

### 3.3 触发拒绝（终端 B）

```powershell
try { Invoke-RestMethod -Uri http://127.0.0.1:8010/generate -Method Post -ContentType 'application/json' -Body '{"text":"hi","max_new_tokens":999}' -TimeoutSec 30 } catch { $_.Exception.Response.StatusCode.value__ }
try { Invoke-RestMethod -Uri http://127.0.0.1:8010/generate -Method Post -ContentType 'application/json' -Body '{"max_new_tokens":4}' -TimeoutSec 30 } catch { $_.Exception.Response.StatusCode.value__ }
```

### 3.4 非法端口（终端 A，先停掉上一个服务）

```powershell
cd labs
..\.venv\Scripts\python.exe scripts\serve.py --model .runtime\models\tiny-llama-merged --port 80
```

### 3.5 停止服务

终端 A 按 `Ctrl+C`。服务停止后终端 B 的下一次请求会重新报「积极拒绝连接」，这是预期行为。

## 4. 预期输出

### `/health`

```json
{
  "status": "ready",
  "model": ".runtime\\models\\tiny-llama-merged",
  "adapter": null,
  "device": "cpu",
  "cancel_on_disconnect": false,
  "chat_template": false
}
```

关键字段：`status=ready`、`device=cpu`。`adapter=null` 表示没有挂 LoRA；`cancel_on_disconnect` 与 `chat_template` 是第 04 章与多轮对话要用的开关，本章默认都是 `false`。

### `/generate`

```json
{"text": "server server server server", "latency_ms": 56.43}
```

- `text` 非空；随机权重模型输出重复词是**预期结果**。
- `latency_ms` 为正数。本机复测 4 token 为 **56.43ms**，这个数值随机器负载波动，**不要当成固定值**，只用来判断量级（几十毫秒）。

### 非法请求

两次都返回 HTTP `422`：

- `max_new_tokens=999` → `detail[0].msg` 为 `Input should be less than or equal to 256`，`loc` 为 `["body","max_new_tokens"]`。
- 缺 `text` → `detail[0].msg` 为 `Field required`，`loc` 为 `["body","text"]`。
- `temperature=9` → 同样 `422`。

### 非法端口

进程退出码 `1`，只打印一行：

```
Use an unprivileged port 1024-65535
```

不监听任何端口，也不会加载模型。

## 5. 验收标准与常见坑

### 验收标准

- [ ] `/health` 返回 `status=ready` 且 `device=cpu`。
- [ ] `/generate` 返回非空 `text` 与正数 `latency_ms`。
- [ ] 服务只监听 `127.0.0.1`，代码里没有 `0.0.0.0`，也没有任何公网入口配置。
- [ ] `max_new_tokens=999`、缺 `text` 两种请求都得到 `422`，且错误信息指向具体字段。
- [ ] `--port 80` 在启动阶段被拒绝，退出码非 0，不产生监听。
- [ ] 能说明 `latency_ms` 不包含客户端网络与锁排队时间，它是服务端计时。

### 验收边界重申

以上六条为**本机已验证**：FastAPI 0.151.0 / uvicorn 0.54.0 / torch 2.6.0+cpu / Windows。**未验证**：鉴权与限流、公网或局域网暴露、多进程与多卡部署、容器化、HTTPS、浏览器端调用。这些不是「做不了」，是**本章没有做，因此不宣称**。

### 常见坑

| 症状 | 原因 | 解法 |
|---|---|---|
| 终端 B 报「由于目标计算机积极拒绝」 | 模型还在加载，服务尚未监听；或终端 A 已退出 | 等到出现 `Uvicorn running on ...` 再请求；确认终端 A 进程还在 |
| 报 `422` 但请求看着没问题 | 缺必填字段，或字段类型、范围不符 | 看响应 `detail[].loc` 与 `msg`，它会指出是哪个字段、违反了哪条约束 |
| 换个终端就找不到 `scripts\serve.py` | 两个终端的工作目录不一致 | 每个终端先 `cd labs`；脚本与产物一律用相对路径，不写绝对路径 |
| 把 `latency_ms` 当成端到端延迟 | 计时只覆盖服务端生成，不含网络与排队 | 端到端延迟要在客户端另用 `time.perf_counter()` 测 |
| 想让多个请求同时进推理 | 全局锁是有意的互斥，不是漏优化 | 先理解锁的保护作用；并发与排队的验收放到第 04 章 |

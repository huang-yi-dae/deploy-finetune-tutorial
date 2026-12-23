# 第 15 章 回灌推理服务：用 merged 模型 + chat template 替换基座

> **验证状态**：**本机已验证** merged Qwen 起服务、`/health` 契约与一次 `/generate`（CPU 24.63s，但回答把 LoRA 误解释成 5G 技术）。**未逐条留档**：关闭 `--chat-template` 的对照输出、以及用统一验证集复跑 merged 两段，本章只给方法，标为未验证。

第 13 章给出了评估口径，第 14 章把 adapter 固化成了一份自洽的权重目录。剩下最后一公里：让推理服务去加载**这份**权重，而不是继续加载基座，也不是在基座上临时挂 adapter。

这一步看起来只是改一个 `--model` 参数，实际有三个容易漏的环节：服务到底读的是哪份权重、对话格式由谁拼、以及「服务起来了」和「模型答对了」是两件事。

## 1. 本章目标

- 说清推理服务为什么加载 merged 目录，而不是「base + adapter」两段式。
- 会用 `--chat-template` 起服务，并读懂 `/health`、`/generate` 的字段契约。
- 能用同一个问题对比基座服务与微调服务的输出，确认服务真的换了权重。
- 能为回灌后的模型列出复验清单，并明确哪些环节尚未验证。

## 2. 原理讲解

### 2.1 服务加载的到底是什么

`scripts\serve.py` 是一个本机 FastAPI 服务，启动时做三件事：`AutoTokenizer.from_pretrained(model_path)`、`AutoModelForCausalLM.from_pretrained(model_path)`，若给了 `--adapter` 再套一层 `PeftModel`。

也就是说 `--model` 决定「权重从哪来」，`--adapter` 决定「是否再叠一层增量」。给 merged 目录时，`--adapter` 应当**不传**：merged 已经把增量算进权重，再挂一次 adapter 就是重复叠加，输出会明显跑偏。

选 merged 的实际理由有三条：

1. **只有一个目录**：服务、镜像、部署脚本都只需要一个路径，不存在 base 与 adapter 版本配错的问题；
2. **少一个依赖**：不传 adapter 时不需要 `peft` 参与加载，换机器时少一类环境问题；
3. **推理框架普遍只吃单目录**：vLLM、SGLang、Ollama 这类服务通常接受一个权重目录，不提供 adapter 热挂能力，merged 是共同可用的形态。

代价同样明确：换模型必须换整份权重，也不能在一台机器上按请求切换多个 adapter。

### 2.2 chat template：谁负责拼对话格式

训练数据是对话式的：一条 user、一条 assistant，再由 tokenizer 的 chat template 渲染成带角色标记的字符串（Qwen 系列是 `<|im_start|>user …<|im_end|>` 这一族标记）。

推理时如果直接把用户输入的原字符串喂进去，模型看到的是**没有角色标记的裸文本**，它的合理反应是「继续写下去」——于是可能复述你的问题、接着提问、或者输出根本没有助手口吻的段落。这不是模型坏了，是输入格式与训练格式不一致。

`--chat-template` 打开后，`/generate` 在生成前会做：

~~~python
tokenizer.apply_chat_template(
    [{"role": "user", "content": req.text}],
    tokenize=False, add_generation_prompt=True,
)
~~~

`add_generation_prompt=True` 是关键的一半：它在末尾补上「该 assistant 说话了」的起始标记，模型才知道轮到自己。少了它，模型会以为还要补一段 user 内容。

### 2.3 怎么确认服务真的在跑新权重

三层证据，从弱到强：

1. **`/health` 自述**：`model` 字段是哪个路径、`adapter` 是否为 `null`、`device` 是什么、`chat_template` 是否打开。它证明的是「进程认为自己加载了什么」。
2. **参数数量**：用 `model_lab.py inspect` 看 merged 目录的参数个数（第 14 章：494,032,768）。它证明的是「磁盘上那份权重是什么」。
3. **同一问题的输出差异**：对基座服务和微调服务发同一条请求，输出不同。它证明的是「这一次请求真的走了新权重」。

三层都要看：只看 `/health`，可能端口没换、旧进程还在；只看输出，可能是采样噪声。固定 `temperature=0`、固定 `max_new_tokens`，差异才有解释力。

### 2.4 链路成功不等于知识正确

本机实测：merged Qwen 起服务后，问「请用一句话说明 LoRA 是什么」，`/generate` 正常返回、`latency_ms` 约 **24.63s**（CPU），但回答把 LoRA 解释成了 **5G 技术**。

这件事必须写在教程里，而不是藏起来：**HTTP 200、字段齐全、延迟合理，只能证明链路通；内容对不对，是另一个维度的验收**。这里的小模型只做了 4 步 LoRA，事实能力并没有被训练出来，答错完全在预期之内。第 13 章的留出集评估之所以要逐例复核，也是同一个道理。

### 2.5 回灌之后的复验清单

把模型换进服务，验收要分四层，缺一层就可能把「能跑」当成「可用」：

1. **契约层**：`/health` 返回 `status=ready`，`model` 指向 merged 目录，`adapter=null`；
2. **生成层**：`/generate` 能返回 `text` 与 `latency_ms`，且不报 4xx/5xx；
3. **对照层**：同一问题在基座服务与微调服务上的输出不同，方向与预期一致；
4. **质量层**：用统一留出集跑一遍指标并逐例看错（第 13 章口径）。

前两层本章已跑通；第三层本章给方法；第四层只有方法、没有本机留档，标为未验证。

## 3. 动手实验

以下命令都在 labs 目录下执行：

~~~powershell
cd labs
~~~

### 3.1 确认 merged 目录就位

~~~powershell
..\.venv\Scripts\python.exe scripts\merge_lora.py --base .runtime\models\Qwen2.5-0.5B-Instruct --adapter .runtime\output\qwen25-0.5b-lora-24 --out .runtime\models\Qwen2.5-0.5B-Instruct-merged
~~~

本机该目录已存在，命令会打印 `Refusing to overwrite` 后退出——跳过它，直接确认目录可用：

~~~powershell
..\.venv\Scripts\python.exe scripts\model_lab.py inspect --model .runtime\models\Qwen2.5-0.5B-Instruct-merged --text "user: hi"
~~~

看到 `parameters: 494032768` 就说明权重完整。

### 3.2 用 merged 权重起服务（带 chat template）

新开一个终端执行，这个进程会一直占住终端：

~~~powershell
..\.venv\Scripts\python.exe scripts\serve.py --model .runtime\models\Qwen2.5-0.5B-Instruct-merged --chat-template --port 8010
~~~

三个参数各管一件事：`--model` 指向 merged 目录、`--chat-template` 打开对话格式拼接、`--port` 选一个 1024–65535 之间的端口（脚本会拒绝特权端口）。`--device` 默认 `cpu`，没有 GPU 时不要改成 `cuda`。

### 3.3 先验契约：/health

在**另一个**终端（同样先 `cd labs`）：

~~~powershell
Invoke-RestMethod -Uri http://127.0.0.1:8010/health -TimeoutSec 10 | ConvertTo-Json
~~~

### 3.4 再验生成：/generate

~~~powershell
$body = @{ text = '请用一句话说明 LoRA 是什么'; max_new_tokens = 16; temperature = 0 } | ConvertTo-Json -Compress
Invoke-RestMethod -Uri http://127.0.0.1:8010/generate -Method Post -ContentType 'application/json' -Body ([Text.Encoding]::UTF8.GetBytes($body)) -TimeoutSec 300
~~~

`/generate` 的请求体只有三个字段：`text`（1–4096 字符）、`max_new_tokens`（1–256，默认 16）、`temperature`（0–2，默认 0）。响应只有 `text` 与 `latency_ms`。

把请求体按 UTF-8 字节发送不是多余的：PowerShell 的 `-Body` 传字符串时按默认编码处理，中文可能被写成问号，服务收到的就是另一句话。

### 3.5 对照实验：同一问题问基座

再开一个终端，用**另一个端口**起基座服务（不带 adapter、带 chat template）：

~~~powershell
..\.venv\Scripts\python.exe scripts\serve.py --model .runtime\models\Qwen2.5-0.5B-Instruct --chat-template --port 8011
~~~

然后对 8011 发同一条请求：

~~~powershell
$body = @{ text = '请用一句话说明 LoRA 是什么'; max_new_tokens = 16; temperature = 0 } | ConvertTo-Json -Compress
Invoke-RestMethod -Uri http://127.0.0.1:8011/generate -Method Post -ContentType 'application/json' -Body ([Text.Encoding]::UTF8.GetBytes($body)) -TimeoutSec 300
Invoke-RestMethod -Uri http://127.0.0.1:8011/health -TimeoutSec 10 | ConvertTo-Json
~~~

两边的 `latency_ms` 与 `text` 放一起比较：健康检查里的 `model` 必须是两个不同路径，输出也应当不同。

### 3.6 缺 chat template 时的对照（未验证留档）

想看症状，可以把 3.2 的 `--chat-template` 去掉重启（端口换 8012），再发同一条请求。本章**没有**为这个对照组逐条保存输出，只给观察点：输入缺角色标记时，模型更容易复述提问、接着自问自答，或输出不带助手口吻的整段文字。要做成证据，就把两次 `text` 一起落盘。

### 3.7 回灌后的质量复验（未验证留档）

按第 13 章口径，用同一份留出集评估 merged 目录（**不传** `--adapter`）：

~~~powershell
..\.venv\Scripts\python.exe scripts\eval_chat.py --model .runtime\models\Qwen2.5-0.5B-Instruct-merged --data data\rag_aug_valid.jsonl --out .runs\eval-merged.json --max-new-tokens 32
~~~

本章**未执行**这一条，因此没有对应分数。要把它当验收，就必须自己跑并把 `.runs\eval-merged.json` 留档——merged 是「权重形态」，不是「质量证明」，分数只能来自重新评估。

## 4. 预期输出

### 4.1 /health

~~~json
{
  "status": "ready",
  "model": ".runtime/models/Qwen2.5-0.5B-Instruct-merged",
  "adapter": null,
  "device": "cpu",
  "cancel_on_disconnect": false,
  "chat_template": true
}
~~~

四个字段对应四个检查点：`status` 为 `ready`、`model` 指向 merged、`adapter` 为 `null`（没有重复叠增量）、`device` 为 `cpu`、`chat_template` 为 `true`。`cancel_on_disconnect` 默认 `false`，只有设置环境变量 `LLM_SERVE_CANCEL_ON_DISCONNECT=1` 才为真，它影响的是流式接口在客户端断开时是否提前停止。

### 4.2 /generate

~~~json
{
  "text": "……（把 LoRA 说成 5G 技术的解释）……",
  "latency_ms": 24630.0
}
~~~

本机实测：普通生成耗时约 **24.63s**（CPU、`max_new_tokens` 为 16 量级、`temperature=0`），**但回答把 LoRA 误解释为 5G 技术**。字段齐全、延迟合理、内容错误，三件事同时成立——这就是 2.4 节那句话的实测依据。

### 4.3 对照结果怎么读

| 观察点 | 基座服务（8011） | 微调服务（8010） | 说明 |
| --- | --- | --- | --- |
| `/health` 的 `model` | 基座目录 | merged 目录 | 两者必须是不同路径 |
| `/health` 的 `adapter` | `null` | `null` | 都是单目录加载，没有热挂 adapter |
| `/health` 的 `chat_template` | `true` | `true` | 对照实验必须同一格式，否则差异无法归因 |
| 同一问题 `text` | 基座风格 | 微调风格 | 差异方向要看是否贴近训练数据的口吻 |
| 同一问题对错 | 本机未逐条留档 | 本机未逐条留档 | 质量层需要 3.7 的评估，不在本章结论内 |

### 4.4 速度预期

CPU 上 0.5B 模型单次十几到几十秒属于正常；`latency_ms` 只统计 `generate` 调用本身，不含服务启动与首次权重加载。第一次请求往往明显更慢，报数时要说清是第几条。

## 5. 验收标准与常见坑

### 验收标准

- [ ] `/health` 返回 `status=ready`，`model` 指向 merged 目录，`adapter` 为 `null`，`device=cpu`。
- [ ] `--chat-template` 已打开，`/health` 的 `chat_template` 为 `true`。
- [ ] `/generate` 返回 `text` 与 `latency_ms` 两个字段，无 4xx/5xx。
- [ ] 同一问题在基座与微调两个端口上的 `model` 路径不同、输出不同，且 `temperature=0`、`max_new_tokens` 一致。
- [ ] 能解释「服务返回正常但内容错误」为何不等于验收通过。
- [ ] 书面写明质量层复验（3.7）在本章未执行，属未验证。

### 常见坑

| 症状 | 原因 | 解法 |
| --- | --- | --- |
| 请求中文变问号或乱码 | PowerShell 把字符串按默认编码写进请求体 | `-Body ([Text.Encoding]::UTF8.GetBytes($body))`，并加 `-ContentType 'application/json'` |
| 输出复述提问、自问自答 | 忘了 `--chat-template`，输入缺角色标记与 assistant 起始标记 | 补参数重启，确认 `/health` 的 `chat_template=true` |
| `/health` 的 `model` 还是基座路径 | 端口没换，旧进程仍在监听 | 先确认端口归属，结束旧进程或换端口重跑 |
| 启动直接退出并提示端口范围 | `--port` 小于 1024 | 选 1024–65535 的端口 |
| 生成的回答比预期更差 | merged 目录上又传了 `--adapter`，增量被叠加两次 | 加载 merged 时不传 `--adapter` |
| 把 24.63s 与 HTTP 200 当验收 | 只验证了链路，没验证内容 | 加 3.5 的对照与 3.7 的留出集评估 |
| 首次请求超时 | 首次要加载权重，被误判为服务卡死 | 先等 `/health` 就绪，再发请求；报耗时注明第几条 |

### 验证状态重申

**本机已验证**：merged Qwen 起服务、`/health` 六个字段、一次 `/generate`（24.63s、内容错误）、merged 目录独立加载（494,032,768 参数）。**未验证**：去掉 `--chat-template` 的对照输出未逐条留档；用留出集复跑 merged（3.7）未执行，因此本章不对回灌后的质量下任何结论；流式接口、并发、鉴权与生产部署均不在本章范围。

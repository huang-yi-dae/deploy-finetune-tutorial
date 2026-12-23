# 第 20 章 把微调模型接进 RAG：检索、注入与端到端问答

第 19 章把 adapter 挂上了服务，模型能按训练过的口吻回话，但它知道的仍然只有权重里的东西。RAG（检索增强生成）换个思路：生成之前先查一遍资料，把查到的片段拼进 prompt，让「模型没记住的事实」从这次查到的上下文里来。

本章不重新实现检索——仓库里的 RAG 工程就是拓展模块 `extensions/rag`，教程侧的 `scripts/rag_bridge.py` 只读导入它的 `rag.py`，把检索结果拼成一次 `/generate` 请求。第 21 章会把这套链路与前面的数据、训练、评估、合并串成闭环，并回答一个更要紧的问题：答案对了，到底该记在谁头上。

> **验证边界**：**本机已验证**＝hash 索引与语义索引的构建、`ask` 的检索选择与生成回答、13 条标题查询的语义评测 Recall@3/MRR（2026-12-23 重跑）、扩展模块前端在真实浏览器中的渲染与一次完整问答；**未验证**＝把本章的 adapter 直接接进前端（需 GGUF 烘焙 + `ollama create`，本章没做）。

## 1. 本章目标

读完并做完本章，你应当能：

- 说明一次 RAG 请求里「建索引 → 主题排序 → 条目排序 → 选择与预算 → 拼 prompt → 生成」各段分别挡掉了什么。
- 在 `labs` 下用 hash 模式建索引，跑通一次 `ask`，看到 `selected_ids`、`context`、`answer` 三个字段。
- 建一次语义索引，用 24 步 adapter 服务回答「宠物叫什么」和「选修课在哪里上课」。
- 解释为什么 hash 向量只能证明接线，不能当作语义检索指标。
- 说清「回答正确」在什么条件下不能归因给微调。

## 2. 原理讲解

### 2.1 先把名词摆齐

- **检索增强生成（RAG）**：生成前先检索，把检索到的文本拼进本次 prompt。回答因此依赖「这一次查到的资料」，而不只依赖模型参数。
- **Embedding**：把一段文本映射成定长数值向量的函数。文本变成向量之后，「像不像」就能用数值比较。
- **索引**：语料预先编码并落盘的向量集合。检索快，是因为查的是索引，不是每次重读语料。
- **两层检索**：先按主题（topic）粗筛，再在选中主题里按条目（item）细排。扩展模块固定 5 个主题，先取 `topic_k=2`，再在这两个主题的 active 条目里排序。
- **余弦相似度**：两个向量的点积除以各自模长。索引里的向量都已做 **L2 归一化**（模长为 1），余弦相似度于是退化成点积，代码里就是 `rag.py` 的 `_dot`。
- **阈值 / 条数 / 上下文预算**：三道闸门。分数低于 `min_item_score` 的不要；已选满 `item_k` 条的不要；拼起来超过 `context_max_chars` 的不要。
- **归因**：说清一个结果由哪一段造成。本章末尾要辨的是「答案来自上下文，还是来自微调权重」。

### 2.2 一次 ask 走了哪七步

`scripts/rag_bridge.py` 的 `ask` 子命令做的事，按顺序是：

1. 查询文本前面拼上 `QUERY_PREFIX`（`rag.py` 里的常量 `Instruct: Retrieve passages that answer the question.\nQuery: `）。建索引和查询必须用同一个前缀，否则向量不在同一空间。
2. 用当前模式把查询编码成向量，并归一化。
3. `rank_topics(k=2)`（`extensions/rag/rag.py:527`）：与 5 个主题向量点积，按分数降序取前 2 个，标记 `selected`。
4. `rank_items`（`extensions/rag/rag.py:549`）：只在选中主题的 active 条目里打分。候选上限 20 条，超过会直接报错，不静默截断。
5. `select_memory(k=3, min_score, context_budget)`（`extensions/rag/rag.py:602`）：按分数顺序过三道闸门，每条被拒都留一条 `Decision` 说明原因（`below_threshold` / `top_k_limit` / `context_budget`）。
6. 每条入选条目渲染成一段固定格式的记忆块：

   ~~~text
   检索记忆（记录于 2026-01-05）：宠物。养了一只叫豆子的橘猫。适用范围：公开演示语料，仅用于示例。
   ~~~

   日期、标题、正文、适用范围都在块里，这样模型能看见「这条记忆有多可信」。
7. 拼 prompt 并 POST 到教程服务的 `/generate`：

   ~~~text
   You are a RAG assistant. Use only the context.
   Context:
   <上一步的 context>
   Question: <原始问题>
   Answer:
   ~~~

   响应体里 `text` 是模型回答，`latency_ms` 是这次生成的服务端耗时。

### 2.3 两种 embedding 模式差在哪

| | hash 模式 | 语义模式 |
| --- | --- | --- |
| 编码器 | 把文本按空白切成 token，每个 token 取 SHA-256 后对 128 取模当桶号 | 本机 Ollama 的 `qwen3-embedding:0.6b` |
| 维度 | 128 | 1024 |
| 是否离线 | 完全离线、零依赖、结果确定 | 需要 Ollama 在跑，且模型已 pull |
| 能证明什么 | 索引、排序、选择、拼 prompt、HTTP 生成这条线接通了 | 语义相近的条目能被排到前面 |

hash 模式有个必须知道的性质：它按空白分词，中文整句是一个 token，只会点亮 128 维里的一个桶，排序接近随机。所以用它答中文问题，答不出内容不代表链路坏了，只代表编码器没有语义。反过来，语义模式下拿到好答案，也不能顺手把功劳记给「检索做得很好」——只有 13 条语料的标题级查询，样本太小。

### 2.4 为什么只读导入，不复制一份

`scripts/rag_bridge.py` 的真实路径是 `ROOT = Path(__file__).resolve().parents[2] / "extensions" / "rag"`，再用 `importlib` 按路径加载 `rag.py`（环境变量 `RAG_REPO_ROOT` 可覆盖）。这样：

- 检索只有一份实现，教程侧不产生「第二份会漂移的 rag.py」；
- 索引写进 `labs` 的运行时目录，不污染扩展模块目录；
- 改 `extensions/rag/rag.py` 的阈值语义，教程实验立刻跟着变，不会出现两边行为不一致。

### 2.5 同一套函数，两组参数

| 参数 | `extensions/rag/app.yaml` | `rag_bridge.py` |
| --- | --- | --- |
| 主题数 `topic_k` | 2 | 2 |
| 条目数 `item_k` | 3 | 3 |
| 最低分 `min_item_score` | 0.40 | -1.0 |
| 上下文预算 | 600 字符 | 1000 字符 |

bridge 故意把阈值放到 -1.0、预算放到 1000，是为了让「选了什么、为什么选」整段暴露出来，方便教学观察；服务端那份配置才是给用户用的。

### 2.6 归因：上下文给的，还是权重给的

RAG 的答案至少有两个来源：这次注入的上下文，和模型参数里的东西。判断办法不是看答案对不对，而是**做对照**：同一问题，去掉上下文再问一次。

- 去掉上下文仍然答对 → 这条事实大概率在权重里（或模型本来就会）。
- 去掉上下文就答不出、加上上下文才答对 → 主要是上下文在起作用。

第 21 章的上下文消融就是干这件事的。本章先记住结论的边界：本章两条「答对了」的记录，其事实都出现在训练数据里，**不能单独归因给微调，也不能单独归因给检索**。

## 3. 动手实验

所有命令都在仓库根下的 `labs` 目录执行，第一条先切过去：

~~~powershell
cd labs
~~~

解释器与 `extensions/rag` 共用仓库根那一份 `.venv`，从 `labs` 看是上一级目录，所以写成 `..\.venv\Scripts\python.exe`；扩展模块的 `run.ps1` 也会向上逐级找到这份环境。

### 3.1 建 hash 索引

~~~powershell
..\.venv\Scripts\python.exe scripts\rag_bridge.py prepare-index --mode hash
~~~

产物在 `labs\.runtime\rag-index\index.json`。命令会打印一份索引摘要，重点看 `topic_count`、`item_count`、`dimension` 三个字段。

### 3.2 起教程模型服务（第二个终端，同样在 `labs` 下）

~~~powershell
..\.venv\Scripts\python.exe scripts\serve.py --model .runtime\models\Qwen2.5-0.5B-Instruct-merged --chat-template --port 8010
~~~

等它就绪（另开一条命令查）：

~~~powershell
Invoke-RestMethod http://127.0.0.1:8010/health | ConvertTo-Json -Compress
~~~

看到 `"status":"ready"` 且 `"chat_template":true` 再去提问。CPU 上首次加载要十几秒，别急着判失败。

### 3.3 用 hash 模式问一次

~~~powershell
..\.venv\Scripts\python.exe scripts\rag_bridge.py ask --mode hash --query "What course am I learning?" --max-new-tokens 4
~~~

`--max-new-tokens` 压到 4 是有意的：这一步只看接线通不通，生成内容本身没有意义。

### 3.4 建语义索引，换 24 步 adapter 服务再问两条

前提：本机 Ollama 在跑，`ollama list` 里能看到 `qwen3-embedding:0.6b`。

~~~powershell
..\.venv\Scripts\python.exe scripts\rag_bridge.py prepare-index --mode semantic
~~~

产物换成 `.runtime\rag-index-semantic.json`，摘要里 `embedding_model` 应为 `qwen3-embedding:0.6b`、`dimension` 为 1024。

关掉 3.2 的服务，改成挂 24 步 adapter 启动：

~~~powershell
..\.venv\Scripts\python.exe scripts\serve.py --model .runtime\models\Qwen2.5-0.5B-Instruct --adapter .runtime\output\qwen25-0.5b-lora-24 --chat-template --port 8010
~~~

再问两条真实问题：

~~~powershell
..\.venv\Scripts\python.exe scripts\rag_bridge.py ask --mode semantic --query "我的宠物叫什么名字？" --max-new-tokens 32
..\.venv\Scripts\python.exe scripts\rag_bridge.py ask --mode semantic --query "我的选修课在哪里上课？" --max-new-tokens 32
~~~

两条都跑完再对照第 4 节的数值。顺手用 `scripts/semantic_rag_eval.py` 生成指标记录（2026-12-23 已重跑，结果见 4.4）：

~~~powershell
..\.venv\Scripts\python.exe scripts\semantic_rag_eval.py --model qwen3-embedding:0.6b --out .runs\semantic-rag-eval.json
~~~

### 3.5 起扩展模块的 RAG 前端（可选）

~~~powershell
cd ..\extensions\rag
.\run.ps1 -Action serve
~~~

浏览器打开 `http://127.0.0.1:7860`，右侧「主题 / 候选 / 结果」三屏会把检索过程摊开。有一点必须讲清：前端下拉框里的模型来自 `extensions/rag/app.yaml`，走的是 Ollama（`qwen3:0.6b` 与三个实验版），**不是**本章的 Qwen2.5-0.5B 24 步 adapter。要把教程侧微调出来的模型接进前端，还得先合并、烘焙 GGUF、`ollama create`（脚本在 `extensions/rag/tools/ollama_import/`），本章没有做，按未验证处理。

## 4. 预期输出

### 4.1 hash 索引摘要

~~~json
{
  "dimension": 128,
  "topic_count": 5,
  "item_count": 13,
  "embedding_model": "hash-smoke-v1",
  "embedding_digest": "offline-hash-v1"
}
~~~

5 个主题、13 条 active 条目、128 维。这组数字本轮实跑得到；语料来自 `extensions/rag/demo/knowledge_base/`，是公开演示语料，不是真实聊天数据。

### 4.2 hash 模式提问

~~~json
{
  "selected_ids": ["identity-1", "identity-2", "preferences-1"],
  "context": "检索记忆（记录于 2026-01-05）：称呼。本人叫阿岚，助手称呼为阿岚。……",
  "answer": { "text": "Based on the provided", "latency_ms": 9247.19 },
  "embedding_mode": "hash"
}
~~~

三个字段各有含义：`selected_ids` 证明选择和预算链条跑完了；`context` 非空证明记忆块拼装正常；`answer.text` 被 4 个 token 截断（`Based on the provided`），`latency_ms` 约 9.2 秒。这条结果同时暴露了 hash 的短板：问题问的是课程，选中的却是称呼、城市、饮料偏好——分桶排序没有语义。

### 4.3 语义索引与两条真实问答

语义索引摘要：`dimension=1024`、`topic_count=5`、`item_count=13`、`embedding_model=qwen3-embedding:0.6b`，`embedding_digest` 以 `ac6da0df…` 开头。

| 查询 | 选中条目 | 回答 | 生成耗时 |
| --- | --- | --- | --- |
| 我的宠物叫什么名字？ | `relationships-1`（宠物）、`identity-1`、`relationships-2` | 根据提供的信息，我的宠物叫豆子。 | 12531.25 ms |
| 我的选修课在哪里上课？ | `courses-1`（选修课时间与地点）、`courses-3`、`experiences-3` | 示例楼三层 | 8097.43 ms |

两次都是第一条上下文就是正确条目，回答只从上下文里取事实。但请注意归因边界：`relationships-1` 与 `courses-1` 都出现在 24 步训练用的 8 个条目里，所以这两条只能说明「检索 + 注入 + 生成接得通」，**不能单独归因给微调，也不能单独归因给检索**。

### 4.4 语义检索指标（本机已验证，2026-12-23 重跑）

13 条标题查询（`请查询<标题>的相关信息。`）的结果：`recall_at_3 = 1.0`、`mrr = 1.0`，记录在 `labs\.runs\semantic-rag-eval-rerun.json`。

这次是真跑：先用 `qwen3-embedding:0.6b`（1024 维）重建语义索引（5 主题 / 13 条目），再逐条编码排序。但一定要看清它的天花板在哪——标题查询与语料高度同源（查询词就是标题），1.0 是这批演示条目的上限，**不是**通用语义检索基准，换真实用户问法一定会掉。

## 5. 验收标准与常见坑

验收（全部通过才算本章完成）：

- [ ] `prepare-index --mode hash` 退出码 0，摘要显示 `topic_count=5`、`item_count=13`、`dimension=128`。
- [ ] `ask --mode hash` 返回非空 `selected_ids` 与非空 `context`，且 `embedding_mode` 为 `hash`。
- [ ] `prepare-index --mode semantic` 摘要里 `embedding_model` 是 `qwen3-embedding:0.6b`、`dimension=1024`。
- [ ] 两条语义提问的第一条上下文分别是 `relationships-1` 与 `courses-1`，回答含「豆子」与「示例楼三层」。
- [ ] 能解释：这两条回答为什么不能单独归因给微调。
- [ ] 能指出 hash 模式为什么不是语义检索。

常见坑（症状 → 原因 → 解法）：

- **`ask` 报连接失败**：症状是 `ConnectionRefusedError` 或 `urlopen error`。
  原因：3.2 的服务没起、端口不是 8010，或服务还在加载。
  解法：先 `Invoke-RestMethod http://127.0.0.1:8010/health` 看到 `ready` 再提问；端口被占时改 `--port` 并同步改 `--server`。
- **索引建好但查询报维度不符或索引过期**：症状是 `EmbeddingInvalidError: 查询向量维数 … 与索引维数 … 不符` 或 `IndexStaleError`。
  原因：索引是 hash 建的，查询却用了 `--mode semantic`（或反过来）；也可能换过 embedding 模型但没重建索引——索引里存了 `embedding_digest`，对不上就拒绝。
  解法：建索引和查询用同一个 `--mode`，换模型后重建对应模式的索引。
- **中文问题在 hash 模式下答非所问**：症状是选中条目与问题毫无关系。
  原因：hash 按空白分词，中文整句一个 token，排序接近随机。
  解法：中文查询改用 `--mode semantic`；不要把 hash 的结果当检索质量结论。
- **检索看起来很准，但回答仍跑偏**：症状是 `selected_ids` 正确、`answer.text` 却答别的。
  原因：上下文被挤掉（`context_budget`）或生成被截断（`max-new-tokens` 太小）；也可能是 0.5B 模型没能守住「只用上下文」的指令。
  解法：先调大 `--max-new-tokens` 看是否恢复；再看 `context` 是否真的包含目标事实；仍不行就如实记录为模型能力限制。
- **把前端渲染当成本章模型跑通**：症状是截图看着正常就写「微调模型已上线前端」。
  原因：前端跑的是 `app.yaml` 里登记的 Ollama 模型（`qwen3:0.6b`），**不是**本章的 Qwen2.5-0.5B 24 步 adapter；渲染已验证，但「微调模型进前端」没做。
  解法：验收里把这两件事分开写——渲染与交互算已验证，模型回灌要另外做 GGUF 烘焙 + `ollama create`，没做就标未验证。

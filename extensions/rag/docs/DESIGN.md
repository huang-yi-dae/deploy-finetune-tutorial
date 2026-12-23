# 本地聊天与两层检索：模块和接口设计

> 状态（2026-11-03）：本文是 2026-10-30 的初始设计，所描述能力现已实现并多轮迭代。当前模型清单、阈值与运行方式以 [README.md](README.md) 和 [AGENTS.md](AGENTS.md) 为准；文中“原始／微调二选一”、仅 base/lora 两个别名和 0.50 阈值属于当时的范围。

2026-10-30 · 初始设计稿。本文只确定模块和接口，不表示页面、服务、Ollama模型导入或知识索引已完成。当前130条微调数据、模型、checkpoint与已有启动脚本均不修改。

具体实现与验收合同见 [SPEC.md](SPEC.md)。本文的缩略示例以SPEC中的字段、边界和错误处理细则补全。

## 1. 首版边界

- 一个本地网页：左侧固定聊天，右侧主题／候选／结果三屏横向轮转。
- 两个后台服务：现有Ollama与本项目HTTP后端。网页由本项目后端直接提供，没有前端开发服务器。
- 原始／微调模型二选一，RAG开／关；不依赖Cherry Studio或Ollama原生聊天界面。
- Embedding固定为 `qwen3-embedding:0.6b`；两层都计算余弦相似度，不接reranker、不训练检索模型。
- 5个主题，每类首版约10条人工整理资料。原184份聊天只作为来源，不直接全量索引。
- 单用户、同时一个请求；历史暂存浏览器内存，不做账号、数据库或多设备同步。
- 全部使用本地模型；无自动下载、上传、训练或依赖升级。

## 2. 最小目录与模块

新增代码只需三个Python文件、一份配置和一个HTML入口。逻辑分模块，首版不为每个类单建目录。

```text
llm/
├── app.py                  # HTTP入口、请求编排、提示词与事件流
├── rag.py                  # 知识库、索引构建、两层余弦检索
├── ollama_client.py        # 本地Ollama接口与流式解码
├── app.yaml                # 应用端口、模型别名、检索与播放参数
├── web/index.html          # 原生HTML/CSS/JS，聊天与三屏展示
├── knowledge_base/
│   ├── raw/                # 已有原始聊天，仅追溯来源
│   ├── corpus.json         # 后续整理的主题和资料条目
│   └── index.json          # 预计算向量及版本元数据
├── output/demo_runs/       # 后续逐次请求的证据记录
└── run.ps1                 # 后续增加serve、index入口
```

已有data/、models/、output/、.venv/继续保留。图中新增路径均为计划；本次不创建空目录。

| 逻辑模块 | 放在哪里 | 责任 |
| --- | --- | --- |
| HTTP与状态 | app.py | 参数验证、可用性检查、单请求锁、发送SSE |
| 对话编排 | app.py | 检索或跳过、组织背景、调用模型、记录结果 |
| 提示词与回复 | app.py | 复用微调instruction、组织历史、按标点/换行分段（兼容旧 `<切分>`） |
| 知识与检索 | rag.py | 读人工资料、检查索引版本、构建向量、两层排序 |
| 模型访问 | ollama_client.py | 查询模型、Embedding、聊天NDJSON解码与超时 |
| 页面 | web/index.html | 聊天状态、三屏焦点、排序动画、事件队列 |

依赖方向：页面 → app → rag／ollama_client。rag只通过传入的embed函数访问模型，不依赖HTTP或页面。首版优先Python标准库HTTP服务与原生JS，复用已有YAML读取能力，不为设计引入新依赖。

## 3. 知识和索引结构

### 人工资料：knowledge_base/corpus.json

```json
{
  "schema_version": 1,
  "topics": [
    {
      "id": "relationships",
      "title": "关系",
      "description": "用户、角色及朋友间的关系、称呼、认识经过和关系变化。"
    }
  ],
  "items": [
    {
      "id": "memory-001",
      "topic_id": "relationships",
      "title": "人物关系示例",
      "text": "小林是用户的同学。",
      "recorded_at": "2026-04-10",
      "validity": "历史记录，当前状态未再次确认",
      "active": true,
      "source": {"file": "chat_XXXX.txt", "lines": [12, 13]}
    }
  ]
}
```

以上是结构示例，不是真实人物事实。五个topic固定为身份、关系、个人经历、课程、偏好与约定；每条资料一个主topic，不复制到多个类占满候选。description要描述内容范围，不能只用两个字的类名做向量。

条目须有来源与时间。失效事实保留追溯但active=false，不进本版索引；冲突先人工处理，不靠相似度决定哪条事实更新。不会自动从微调合成样本提取“真实记忆”。

### 向量索引：knowledge_base/index.json

保存schema_version、corpus_sha256、embedding_model、embedding_digest、dimension、query_prefix、topic_vectors与item_vectors。向量与条目按稳定id对应，不依赖数组位置猜身份。

建库时把主题的title＋description、条目的title＋text＋必要时间分别编码并归一化。每次只计算查询向量。更改资料、模型digest、查询约定或向量维数后，旧索引不可继续使用；写临时文件、完整校验后原子替换。建库不与聊天并行。

## 4. 检索合同

1. query由当前消息与必要的最近两条历史组成，确定性拼接，不额外调用聊天模型做分类。日志保留实际query。含糊指代依然可能失败，不宣称已自动消解。
2. 计算5个主题与query的余弦相似度，降序取前2个主题。
3. 展开选中两个主题的全部活跃条目，合并后统一计算query与条目向量的余弦相似度。
4. 按条目分数统一排序，最多选前3条；不保证两个主题各占名额。
5. 仅选达到配置门槛、且能够完整放入背景预算的条目。门槛可先以0.50实验，需用开发题校准，不能当通用最优值。
6. 没有合适条目则selected=[]，聊天仍继续；明确问往事却无依据时让模型承认不知道。RAG开启但索引不可用是配置错误，不偷偷当作RAG关闭。

全部分数保留原始余弦值，范围[-1,1]，不是正确概率。主题分数和条目分数分别显示，不互相相乘或做每题min-max缩放；同分按id稳定排序。原始分数排序，页面只格式化显示三位小数。

首版没有第三主题回退，也没有隐藏的全库补搜，界面展示与实际范围一致。主题路由可能漏掉证据，作为可见失败记录，后续再决定是否增加回退。

## 5. 模型与提示词边界

app.yaml维护base、lora两个逻辑别名，前端只提交别名，不传任意模型路径。对应Ollama实际名称及digest在状态接口中报告。lora尚未完成合并／导入时标为不可用，不把课程旧adapter或原始模型冒充聊天微调模型。

生成时明确关闭思考模式。两种聊天模型使用相同提示词、历史、检索结果和生成设置；量化与模板差异应在对照结果里记录。首版由用户手动切换对照，不额外同时生成两份回复。

### 保持当前微调输入组织

从data/finetune.json读取一致的instruction，只读取规则，不把样本答案作为运行时知识库。构造背景：可选记忆 → 最近历史 → 当前user。然后向Ollama发送一个user消息，其content为instruction＋换行＋序列化背景。

背景中的user / assistant是文字标签，不擅自改成另一套原生多轮输入。历史assistant保存该轮完整回复（内容；旧 `<切分>` 仅作兼容），视觉上多条消息仍算一个assistant回合。模型别名或RAG模式切换时开启新对话，防止混入另一种模式生成的历史；运行／动画播放中禁止切换。

模型输入预算超限时优先移除最旧完整回合，不切断一条记忆或当前问题；仍超限则明确拒绝本次请求。记录实际传入的history和memory，不能只记录裁剪前的内容。具体token预算与Ollama导入模板在实施时核验，不能把本地微调的166-token上限当作RAG运行时长度结论。

## 6. HTTP接口

默认仅监听127.0.0.1:7860，网页与API同源。建议接口只有三个：

| 方法与路径 | 返回 | 用途 |
| --- | --- | --- |
| GET / | HTML | 单页入口 |
| GET /api/status | JSON | Ollama、模型、索引与生成配置的可用性 |
| POST /api/chat | SSE事件流 | 一次完整的检索与回复 |

建库使用离线命令，不放进聊天请求，不另加索引管理页面。后续计划命令为 `run.ps1 -Action index` 与 `run.ps1 -Action serve`，当前尚不可运行；已有check／finetune入口不改语义。

### GET /api/status

```json
{
  "ollama_ready": true,
  "models": {
    "base": {"name": "配置的原始模型名称", "available": true, "digest": "实际摘要"},
    "lora": {"name": null, "available": false, "digest": null},
    "embedding": {"name": "qwen3-embedding:0.6b", "available": true, "digest": "实际摘要"}
  },
  "index": {"ready": true, "topic_count": 5, "item_count": 50, "version": "实际索引摘要"},
  "settings": {"topic_k": 2, "item_k": 3, "min_item_score": 0.5, "stage_min_ms": 1000}
}
```

示例不代表本机就绪。base可用时即使lora缺失也能聊天；索引／Embedding缺失只阻止RAG模式。状态接口不返回资料正文或向量数组。

### POST /api/chat 请求

```json
{
  "request_id": "浏览器生成的唯一UUID",
  "model": "lora",
  "rag_enabled": true,
  "history": [
    {"role": "user", "content": "上次那个礼物呢"},
    {"role": "assistant", "content": "你说哪个"}
  ],
  "message": "就是那只鹅"
}
```

history不含本次message，只接受user／assistant，不接收前端自定义system指令。服务端验证非空消息、长度和逻辑模型别名。首版不在服务器保存完整会话；前端提交上一轮成功后的历史，后端保存逐次审计记录。

同一时间只允许一个活跃请求。受理前校验失败返回普通JSON错误：400无效请求、409服务忙或request_id重复、503所选模型／RAG资料不可用。未就绪不占用长时间事件流。

普通错误统一为 `{"request_id":"r1","error":{"code":"INDEX_NOT_READY","message":"知识索引尚未构建","retryable":false}}`。固定错误码包括INVALID_REQUEST、CHAT_BUSY、DUPLICATE_REQUEST、OLLAMA_UNAVAILABLE、MODEL_NOT_READY、INDEX_NOT_READY、INDEX_STALE、UPSTREAM_TIMEOUT、UPSTREAM_DISCONNECTED、EMPTY_REPLY；流内失败沿用同一code，但放在request.error的payload里。retryable表示同一配置是否值得重试，不代表客户端应自动重发。

## 7. SSE事件合同

使用fetch POST读取 `text/event-stream`，不用只能发GET的EventSource，也不用WebSocket或第二个回调服务。Ollama聊天返回的NDJSON由ollama_client解码，再转换成我们自己的事件。

响应禁用缓存。请求编排在工作线程运行，经队列把事件交给HTTP输出；等待模型时每15秒发送SSE注释心跳，不占业务seq，不伪造进度。这样长时间CPU生成也能保持连接并让页面显示仍在等待。

所有事件统一包含request_id、单调递增seq、event和payload；elapsed_ms由后端单调时钟统计，是真实请求耗时。前端忽略其他request_id或重复seq。

```text
id: 3
event: topics.ranked
data: {"request_id":"r1","seq":3,"event":"topics.ranked","elapsed_ms":143,"payload":{"topics":[{"id":"relationships","title":"关系","score":0.82,"rank":1,"selected":true}],"selected_topic_ids":["relationships","experiences"]}}

```

真实topics事件必须包含全部5个主题，不只返回选中的两类。上例为格式节选，分数是示意值。

| event | payload主要内容 | 页面动作 |
| --- | --- | --- |
| request.started | model别名、实际名称、RAG开关、索引版本 | 清空上轮检索，进入运行态，锁滑动与发送 |
| retrieval.started | 实际query | 显示正在查询，尚未有分数时不伪造分数 |
| topics.ranked | 全部主题、分数、rank、selected_topic_ids | 焦点进入主题屏，排序并选中两类 |
| items.ranked | 两类下全部候选、分数、rank、来源 | 焦点进入候选屏，执行条目排序 |
| memory.selected | 最终条目、context、实际topic_k/item_k/门槛、耗时 | 突出最终采用条目，候选屏仍保留未选项 |
| retrieval.skipped | reason=rag_disabled | 三屏标为本轮未检索，跳过排序动画 |
| response.started | 实际模型名称 | 焦点准备进入结果屏，显示生成中 |
| response.delta | text增量 | 缓存并更新回复，不把跨块旧切分标记露出来 |
| response.completed | 完整text、segments、done_reason、生成耗时 | 按最终分段校准聊天气泡 |
| request.completed | 总真实耗时、日志保存状态 | 标记后端结束，等待动画队列播放完 |
| request.error | code、stage、message、retryable | 标失败位置、退出等待，不伪装正常完成 |

items.ranked的单条候选：id、topic_id、title、text、recorded_at、validity、source、score、rank。memory.selected以id引用候选，并附实际传入context，不传向量。无命中仍发送空的memory.selected。

正常RAG事件顺序：started → retrieval.started → topics → items → memory → response.started → delta若干 → response.completed → request.completed。RAG关闭改为started → skipped → response…。

每个请求恰有一个终态：completed或error，失败后不再发completed。模型超时、断流或缺失done消息都不算正常结束；页面保留部分回复并标未完成，不将其写入下一轮成功历史。浏览器连接中断不自动重发；后端关闭上游读取、停止向失效连接写入并释放请求锁，最多等待到上游超时。

## 8. 回复切分合同

最终由后端按句末标点（`。！？…`）和换行分割，逗号不切分；旧模型的 `<切分>` 兼容，`</切分>` 先剥离。去除各段首尾空白、丢弃空段，最多保留3段（多出的并回第三段），segments为最终权威结果。原始完整text同时保留用于历史和审计，不把来源、编号或检索分数混入聊天回复。

前端流式显示时对旧标记保留可能构成标记的末尾前缀，例如某块结束于 `<切`，下一块到来后再判断，避免闪出半个标记；对新模型则按完整句末标点即时分段。最终以response.completed的segments校准；全空回复是错误。显示为多个气泡不代表进行了多次模型调用。

## 9. 页面状态与播放

左侧固定：原始／微调下拉、RAG开关、聊天记录、输入框、发送按钮。右侧固定三个步骤屏：主题、候选、结果；中心屏清晰，相邻屏模糊并露出一部分。结果屏展示最终采用资料、真实耗时和已生成回复，可与左侧同一份回复状态共享，不再生成第二遍。

```text
idle → running → draining → complete
            └──────────────→ error
```

- running：后端仍工作；发送、配置切换和手动翻屏都锁定。
- draining：后端已完成，但展示队列尚未播完；继续锁定，不提前解锁。
- complete：回复已收完、动画队列结束，解锁手动翻屏、输入与模式切换。
- error：显示失败阶段并解锁返回／新请求；不是成功完成，不能留在无限等待状态。

锁定覆盖触摸拖动、鼠标拖动、横向滚轮、方向键、分页点和导航按钮，不能只禁用按钮。后台页面返回时按队列继续，不因定时器节流永久卡住。

前端使用一个事件存储和一个展示队列。计算完成可立即排队，动画不阻塞后端。主题与候选阶段最短展示时长默认各1000ms；等待真实结果超过1秒时不再额外加完整1秒。数据与真实耗时即时保存，焦点和排序按队列呈现，不越级闪现未来屏幕。

聊天流在数据层即时接收；如果结果屏尚未到焦点则先缓存，进入结果阶段后再显示已有内容并接续流。慢生成时仍可看真实进行中的状态。动画使用的时长明确标为展示设置，不伪造模型计算耗时。

首版最多展示两组共约20个候选。条目卡以id保持身份，位置随排名变化；可以展开详情，运行中展开详情不触发横向跳屏。全部分数与选中依据来自后端。

## 10. 核心Python内部接口

```python
# ollama_client.py
list_models() -> list[ModelInfo]
embed(texts: list[str]) -> list[list[float]]
chat_stream(messages: list[dict], model: str, options: dict) -> Iterator[ChatChunk]

# rag.py
build_index(corpus_path: Path, embed_fn, model_info) -> IndexSummary
load_index(corpus_path: Path, index_path: Path, model_info) -> KnowledgeIndex
rank_topics(query_vector, index, k=2) -> list[TopicScore]
rank_items(query_vector, topic_ids, index) -> list[ItemScore]
select_memory(items, k=3, min_score=0.5, context_budget=None) -> Selection

# app.py
build_query(history, message) -> str
build_prompt(instruction, history, message, selection) -> PromptSnapshot
split_reply(text: str) -> list[str]
run_chat(chat_request, emit_event) -> None
```

类型名是接口约定，实施时可用dataclass，不额外引入验证框架。run_chat通过emit_event统一发状态，HTTP只负责将事件序列化；可视化无需访问模型内部或轮询日志文件。

## 11. Ollama调用与启动

- GET /api/tags：模型存在性、名称和digest。检查已有服务，不重复启动第二个Ollama服务。
- POST /api/embed：使用qwen3-embedding:0.6b，文档批量预计算，query逐次计算；truncate=false。
- POST /api/chat：实际base／lora模型、stream=true、think=false；读取真实done与耗时字段。
- 对CPU／小内存先顺序完成Embedding再生成；可用keep_alive=0释放Embedding模型，不要求两个模型常驻。

后续serve启动脚本：检查配置 → 探测Ollama → 校验模型与索引 → 启动本地后端 → 确认HTTP就绪 → 打开浏览器。缺少lora或索引时页面显示具体不可用能力，不自动下载／导入／建库。缺少Ollama服务则明确提示先启动Ollama；停止脚本仅停止本项目后端，不停止用户已有Ollama。

索引命令只使用人工确认的corpus，不改raw、data、模型或adapter。checkpoint合并与Ollama导入作为独立准备步骤，不能在打开网页时悄悄执行。

## 12. 证据与验收

每次运行写一份output/demo_runs/request_id.json：请求配置、原始及实际采用历史、实际query、主题与条目分数、选中id／context、模型名称／digest／生成参数、完整实际prompt、raw_answer、segments、各阶段真实耗时、终态及错误。仅本地保存，错误也留记录。日志写入失败须告知，不能宣称证据已保存。

实施验收按完整流程，而非只看HTTP 200：

1. 离线索引5主题约50条，重复同输入得到相同排序；修改corpus后能拒绝旧索引。
2. 一次RAG请求实际只检索选中两类；页面5主题及候选分数与后台一致，最后context与传入模型内容一致。
3. 后台瞬间完成时仍按序播放；后台很慢时无假分数。running与draining全部导航入口锁定，完成后才可回看。
4. RAG关时不发Embedding请求，不展示上轮记忆；无相关资料仍能闲聊，不编造往事。
5. base与lora使用同一输入组织；不可用的lora不能回落到base冒充微调效果。
6. 跨流块的句末标点/旧切分标记、空回复、模型断流、刷新／断开、失败重试均能正确退出等待，不重复提交历史。
7. 启动检查不调用训练、不改130条数据，不修改模型／checkpoint；网页本地可完成输入、回复、检索展示和回看。

先落实人工corpus与本地模型可用性，再做事件流和原生页面，最后接焦点轮转与动画。不把这份设计的接口表当成已实现能力。

## 资料依据

- [Ollama聊天API](https://docs.ollama.com/api/chat)：消息、流式开关、think、done及耗时。
- [Ollama Embedding API](https://docs.ollama.com/api/embed)：文本数组、truncate和模型加载时长。
- [Ollama模型列表](https://docs.ollama.com/api/tags)：本地模型名称及digest。
- [Qwen3 Embedding 0.6B](https://ollama.com/library/qwen3-embedding:0.6b)：选定的Embedding模型。

模块划分、SSE事件、界面状态及接口路径是本项目设计，不是Ollama自带的检索接口；实施时验证本机服务版本与参数支持。

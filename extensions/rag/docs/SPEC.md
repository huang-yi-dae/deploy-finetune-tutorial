# 本地聊天与两层检索演示 SPEC

> 状态（2026-11-03）：本文是 2026-10-30 的初始实现合同，现已实现并多轮迭代。当前能力、模型别名（base/lora/v31/retrieval/multiturn）与检索阈值（0.40）以 [README.md](README.md)、[AGENTS.md](AGENTS.md) 和 `app.yaml` 为准；文中仅允许 base/lora、lora 为 null、0.50 阈值等内容属于当时的首版范围。

版本：v0.1 · 日期：2026-10-30 · 状态：已实现并迭代（初始合同）。这里的 v0.1 是**本文档**的版本；**应用版本**只看 `app.py` 的 `APP_VERSION`（当前 0.33.7）与 README 顶部，两者不要混读。

依据：[DESIGN.md](DESIGN.md)及本轮已确认交互。DESIGN解释架构，本文约定实现行为与验收；本文不改变AGENTS.md、人工微调数据或已有微调入口。本文中的接口、命令和示例都不是已实现能力。

## 1. 交付范围与完成条件

交付一个本地网页：左侧固定聊天，右侧三个横向步骤屏；用真实Ollama响应完成主题检索、条目检索和生成，并能回看本轮过程。

必须满足：

1. base／lora模型可选择，RAG可开关；缺少某项能力时明确禁用，不冒充已就绪。
2. 5主题选2个，检索这2类下面的条目，最终选至多3条；两个排序阶段均为余弦相似度。
3. 右侧依次聚焦主题、候选、结果；计算和播放分离，真实数据决定卡片排名。
4. 从发送至回复结束且播放结束，不能手动切屏；失败时明确退出等待并允许回看失败前数据。
5. 一次请求只有一次聊天模型生成。左侧气泡与右侧结果共享这份输出。
6. 能以真实模型完成四种模式：base/RAG关、base/RAG开、lora/RAG关、lora/RAG开。模型未导入时可分阶段开发，但最终四模式验收不能标成完成。

不做：reranker、自动记忆写回、自动事实抽取、云端调用、账号、会话数据库、QQ收发、桌面客户端接入、自动训练或模型下载。首版不提供用户取消接口；浏览器断开仍须处理资源回收。

## 2. 模块与文件合同

| 文件 | 必须承担 | 不承担 |
| --- | --- | --- |
| app.py | HTTP、请求验证、单请求锁、编排、提示词、SSE、运行记录 | 不重新实现模型推理或向量算法 |
| rag.py | corpus校验、离线索引、版本检查、两层排序、资料选择 | 不生成对话、不读前端状态 |
| ollama_client.py | tags、embed、chat的本地HTTP调用及NDJSON解码 | 不决定分类、排名或焦点 |
| web/index.html | 原生HTML/CSS/JS；聊天、事件读取、三屏和播放状态 | 不计算检索分数、不直连Ollama |
| app.yaml | 模型别名、端口、检索、生成与展示参数 | 不保存私人聊天内容 |

复用现有Python环境与YAML依赖，不安装／升级依赖。可用标准库ThreadingHTTPServer、urllib与队列完成。逻辑可用函数或dataclass，不为每个小模块再建包。

仅新增必要路径：knowledge_base/corpus.json、knowledge_base/index.json、web/index.html、output/demo_runs/。raw/、data/、models/、原checkpoint均只读。不得在data/里放运行时聊天日志。

## 3. 应用配置

以下为计划配置，模型名称必须经本机探测后填写：

```yaml
server:
  host: 127.0.0.1
  port: 7860
ollama:
  url: http://127.0.0.1:11434
  connect_timeout_s: 5
  read_timeout_s: 300
  request_timeout_s: 900
models:
  base: qwen3:0.6b
  lora: null  # 待完成聊天LoRA合并、导入和核验
  embedding: qwen3-embedding:0.6b
retrieval:
  topic_k: 2
  item_k: 3
  min_item_score: 0.50
  context_max_chars: 600
generation:
  think: false
  temperature: 0.7
  top_p: 0.8
  top_k: 20
  seed: 2026
  num_ctx: 4096
  num_predict: 256
  prompt_max_tokens: 3072
presentation:
  stage_min_ms: 1000
```

约束：host仅允许本机回环；模型名由后端配置解析，不接受前端传模型路径或服务URL。think固定false；首版topic_k固定2、item_k固定3。阈值0.50和上述生成参数是首轮实验起点，修改后须记录，不承诺最优。两个聊天模型使用相同generation设置。

read_timeout是上游连续无数据的最长等待，request_timeout是本次请求总期限；心跳不能无限延长总期限。首版无自动请求重试。

## 4. 人工知识库

### 4.1 corpus格式

```json
{
  "schema_version": 1,
  "topics": [
    {"id": "relationships", "title": "关系", "description": "用户、角色与第三人的明确关系、称呼及关系变化。"}
  ],
  "items": [
    {
      "id": "memory-001",
      "topic_id": "relationships",
      "title": "人物关系",
      "text": "一条经过核对的事实。",
      "recorded_at": "2026-04-10",
      "validity": "描述当时状态，尚无后续确认",
      "active": true,
      "source": {"file": "chat_XXXX.txt", "lines": [12, 13]}
    }
  ]
}
```

这是字段示例，topic数组省略了另外4类；示例文件名不能直接当正式资料。正式主题必须恰有以下5个：

| id | title |
| --- | --- |
| identity | 身份 |
| relationships | 关系 |
| experiences | 个人经历 |
| courses | 课程 |
| preferences | 偏好与约定 |

校验规则：

- 所有id唯一、非空；topic_id必须存在。主题description非空，明确本类范围。
- 每类1—10条active条目；演示目标约50条，开发可从每类少量开始。超额直接报错，不静默截掉未展示的条目。
- title、text、validity非空；recorded_at为YYYY-MM-DD或null，null在界面显示“时间未知”，不能编日期。
- source.file必须是raw/内存在的文件名；lines是非空、去重、升序的1起始行号，不能越界。保留原始“我／对方”到角色的对应说明，不反转事实主体。
- active=false的旧记录仍可追溯，不编码、不评分、不进入context。冲突由人工先处理。
- 正式corpus只使用人工核对的原始资料，不从合成微调情境新增人物事实。不要求把184份raw全部处理完才能做演示。
- JSON写UTF-8无BOM。建库严格校验全部字段，错误包含条目id与原因，不边跳过边宣称成功。

### 4.2 索引结构和版本

index保存schema_version、corpus_sha256、embedding_model、embedding_digest、dimension、query_prefix、normalization、topic_vectors、item_vectors。两组vectors均为id到向量的映射；不把裸数组次序当成条目身份。

corpus_sha256计算方式固定：解析corpus后，用ensure_ascii=false、sort_keys=true、separators=(',', ':')序列化为UTF-8，再算SHA256。向量用L2归一化；零向量、非有限数值、返回数量或维数不一致均失败。

输入Embedding文本固定为：主题=`title + '\n' + description`；条目=`title + '\n' + text + '\n记录时间：' + 日期或未知 + '\n适用范围：' + validity`。索引只编码active条目。

建库批次最多8条，truncate=false。查询任务前缀固定为 `Instruct: Retrieve passages that answer the question.\nQuery: ` 并存入索引。文档不加该查询前缀。

corpus摘要、Embedding名称／digest、维数、前缀约定任一不符，RAG不可用并要求重新建库。构建先写临时文件，全部验证后原子替换；失败保留原索引。serve与index使用同一进程互斥机制，服务运行期间拒绝重建，避免读取半更新资料；不影响独立运行的Ollama。

## 5. 单次请求的计算顺序

### 5.1 检索query

最多采用history最后两条消息，各取前200个Unicode码点，再加完整当前message，固定拼接：

```text
最近对话：
user: ...
assistant: ...
当前提问：
...
```

history为空时省略“最近对话”部分。该文本再加索引query_prefix编码。记录原message和实际query，不额外调用LLM改写或分类。首版不保证正确消解代词。

### 5.2 两层排序与选取

1. query只编码一次，与5个主题逐个点积，得到归一化向量的余弦值。
2. 按score降序、id升序稳定排序；取前2个主题，返回全部5个主题及rank/selected。
3. 合并这2个主题下所有active条目，最多20条，与同一个query向量逐个评分。不得暗中检索未选中的3个主题。
4. 统一按score降序、id升序排序。主题分数不乘到条目分数里；不强制每个主题各选一条。
5. 过滤score低于min_item_score的条目；按序尝试放入完整的记忆背景块，总数最多3条，context最多600个Unicode码点。不截断一条事实；某条放不下可跳过并继续尝试后面的较短条目。
6. 结果保留candidate_ids、selected_ids及每个未选条目的原因：below_threshold、context_budget或top_k_limit。界面展示理由，不能只用颜色暗示。

所有score使用完整精度比较，界面只显示小数点后3位；范围[-1,1]，明确是相似度，不是正确概率。没有重排模型、二次模型评分、第三主题回退或全库补搜。

selected为空是有效检索结果，仍进入生成；不把“相似度高”写成“证据保证能回答”。索引缺失／过期则是错误，不能冒充空命中后继续。

### 5.3 生成输入

从data/finetune.json读取全体样本一致的instruction；若不一致则配置错误。只读取规则，不把这些output作为RAG资料。

背景顺序：可选记忆块 → 完整历史回合 → 当前user。记忆块格式为 `检索记忆（记录于 日期或未知）：标题。正文。适用范围：说明`；没有记忆则整个块省略，不注入“无记忆”的占位文字。

每条历史写作 `role: content`，保留内容（旧模型的 `<切分>` 仅作兼容）；当前message写为最后一条 `user: message`。Ollama messages只有一个user项，其content为 `instruction + '\n' + 背景`，不另加system或把历史改成原生多轮。由Ollama的Qwen3聊天模板包装。

使用本地同源tokenizer的非思考聊天模板估算完整输入，预留与Ollama导入模板差异空间，最多3072 tokens。超出时从最早完整user/assistant回合开始移除；不截断消息、当前问题或已选择记忆。仍超限返回INPUT_TOO_LONG。

memory.selected必须在输入预算处理完成后才发出，context与实际发给模型的背景逐字一致。prompt_max_tokens及导入模板匹配须在真实模型接入时验收；不能以字符串长度代替token检查，也不能把微调预检的166 tokens作为RAG容量。

## 6. HTTP合同

绑定127.0.0.1:7860，所有路径同源。只有GET /、GET /api/status、POST /api/chat；不存在训练、下载或写记忆的Web接口。

### 6.1 GET /api/status

返回200 JSON；部分能力不可用仍返回200，以字段说明。字段：

| 字段 | 类型和含义 |
| --- | --- |
| version | string，应用版本（`x.y.z`，唯一来源是 `app.py` 的 `APP_VERSION`） |
| warmup | state:string（idle/loading/ready/failed）、ready:boolean；只有 loading 为 false，idle 视为就绪 |
| ollama_ready | boolean，能否访问本地服务 |
| models.<别名> / models.embedding | 各含name:string或null、available:boolean、digest:string或null；别名集合以配置为准（含实验项） |
| model_options | 数组，每项含id、label、short_label、name、available、digest、experimental：前端下拉框按它渲染，实验项必须可识别 |
| index | ready:boolean、reason:string或null、topic_count:int、item_count:int、version:string或null |
| settings | topic_k、item_k、min_item_score、context_max_chars、stage_min_ms |
| generation | 当前固定生成配置，供对照查看 |

顶层字段集合由 `tests/test_app.py::StatusContractTests` 钉住：增删字段必须同时更新本表。

lora名称未配置或未导入则available=false，禁止选中；不得回落到base冒充lora。没有Embedding／索引仍可使用RAG关的可用聊天模型。status不得返回资料正文、向量或私人历史。

### 6.2 POST /api/chat

Content-Type必须为application/json，body最多128KiB。请求字段全部必填，未知字段拒绝：

```json
{
  "request_id": "b6f20c1d-aafa-4a6a-9319-d3df660a53f8",
  "model": "lora",
  "rag_enabled": true,
  "history": [
    {"role": "user", "content": "刚才说的那个东西呢"},
    {"role": "assistant", "content": "你说哪个"}
  ],
  "message": "那只鹅"
}
```

- request_id是合法UUID，每次显式发送／重试重新生成；不把任意字符串拼成日志路径。
- model只允许base或lora；rag_enabled必须是boolean，不接受字符串true。
- message去除首尾空白后须非空，最多1000个Unicode码点。
- history最多40条，只含role/content；只接受已成功完成的user/assistant成对回合，偶数条，首条user、末条assistant；每条非空、最多2000个Unicode码点。空数组有效。
- history不含本次message，也不含系统指令、错误回复或视觉上拆开的独立assistant气泡。
- 前端切换model或RAG时清空成功历史并开始新对话；运行／播放时禁用切换。

每个服务进程只受理一个活跃请求。被受理过的最近100个request_id在进程内去重，包括成功和失败；无效参数不占用id。服务重启不保证跨进程幂等，不自动重发未确认请求。

### 6.3 受理前错误

```json
{
  "request_id": "b6f20c1d-aafa-4a6a-9319-d3df660a53f8",
  "error": {"code": "INDEX_NOT_READY", "message": "知识索引尚未构建", "retryable": false}
}
```

无合法request_id时该字段为null。HTTP状态：

| 状态 | code |
| --- | --- |
| 400 | INVALID_REQUEST、INPUT_TOO_LONG |
| 405 | METHOD_NOT_ALLOWED（路径存在但方法不对，带 Allow 头；未知路径仍是 404） |
| 413 | REQUEST_TOO_LARGE |
| 415 | UNSUPPORTED_MEDIA_TYPE |
| 409 | CHAT_BUSY、DUPLICATE_REQUEST（同一 request_id 已有运行记录时，即使本进程是重启后的新进程，也按重复受理拒绝；运行记录不得被覆盖） |
| 503 | OLLAMA_UNAVAILABLE、MODEL_NOT_READY、INDEX_NOT_READY、INDEX_STALE、DATA_INVALID |

错误不开始SSE。先验证请求，再检查重复id、并发占用和所需能力；成功受理后冻结本轮配置与索引快照，客户端不能中途修改。

## 7. SSE合同

成功受理返回200、Content-Type=text/event-stream; charset=utf-8、Cache-Control=no-cache。前端通过fetch POST的ReadableStream读取，不使用EventSource。

每个业务事件格式：

```text
id: 1
event: request.started
data: {"request_id":"b6f20c1d-aafa-4a6a-9319-d3df660a53f8","seq":1,"event":"request.started","elapsed_ms":0,"payload":{"model":"lora","model_name":"实际Ollama名称","model_digest":"实际模型摘要","rag_enabled":true,"index_version":"实际索引摘要"}}

```

request_id匹配本次请求；seq从1开始连续递增，id与seq一致，event字段与事件名一致；elapsed_ms为后端单调时钟的累计真实毫秒数，不受动画控制（实现用 `time.perf_counter()`：Windows 上 `time.monotonic()` 粒度约 15.6ms，会把耗时量化成 0/15/31ms）。终态事件（request.completed / request.error）的 elapsed_ms 与 payload 里的 total_ms 取同一时刻、同一口径（都在写运行记录之前量），两者必须相等；落盘耗时不计入。每15秒无业务输出时发送 `: heartbeat` 注释及空行，不增加seq。

| 事件 | 必须字段（均在payload内） |
| --- | --- |
| request.started | model、model_name、model_digest、rag_enabled、index_version（RAG关为null） |
| retrieval.started | query |
| topics.ranked | topics:[TopicScore]、selected_topic_ids:[string] |
| items.ranked | items:[ItemScore]、selected_topic_ids:[string] |
| memory.selected | selected_ids:[string]、context:string、decisions:[{id,selected,reason}]、retrieval_ms:number |
| retrieval.skipped | reason固定rag_disabled |
| response.started | model_name、model_digest |
| response.delta | text:string，非空增量，不是累计全文 |
| response.completed | text:string、segments:[string]、done_reason:string、generation_ms:number、removed_turns:number（token 预算裁掉的较早轮数，前端必须明示） |
| request.completed | total_ms:number（从**受理**起算，含冻结准备，不含客户端传输）、log_saved:boolean、log_error:string或null |
| request.error | code、stage、message、retryable、total_ms（可选，失败时已耗真实毫秒） |

TopicScore包含id/title/description/score/rank/selected；全部5项、rank为1—5、恰有2项selected=true。ItemScore包含id/topic_id/title/text/recorded_at/validity/source/score/rank；返回真实候选全集、统一排名，不能只返回最终3条。decisions覆盖每个候选，选中项reason=null。

上述SSE样例中的名称和摘要仅为占位说明；实际事件必须使用本轮真实模型及索引元数据。

### 7.1 顺序与终态

```text
RAG开：request.started → retrieval.started → topics.ranked → items.ranked
       → memory.selected → response.started → response.delta若干
       → response.completed → request.completed

RAG关：request.started → retrieval.skipped → response.started
       → response.delta若干 → response.completed → request.completed
```

每个阶段事件只发一次，delta可多次。正常完成必须先收到Ollama done=true，且done_reason=stop、最终回复非空。达到长度限制时以GENERATION_TRUNCATED失败并保留部分文本，不将其冒充完整回复。

受理后的错误只能发request.error，不能再发completed；错误可以发生在任意非终态。流内错误仍是已经打开的HTTP 200，因此不能仅凭HTTP状态判断成功。

流内code至少覆盖OLLAMA_UNAVAILABLE、MODEL_NOT_READY、EMBEDDING_INVALID、INDEX_STALE、INPUT_TOO_LONG、UPSTREAM_TIMEOUT、UPSTREAM_DISCONNECTED、GENERATION_TRUNCATED、EMPTY_REPLY、INTERNAL_ERROR。stage取query_embedding/topics/items/prompt/generation/internal之一。基础模型缺失、资料失效等非瞬时问题retryable=false；超时等可为true，但前端不自动重试。

工作线程执行编排，经线程安全队列输出；HTTP线程独立发心跳。连接中断时关闭上游读取，最迟在配置超时内释放运行锁。先前请求仍占锁时新请求返回CHAT_BUSY。不得产生两个后台生成任务后只让页面隐藏一个。

前端须处理UTF-8字符、SSE行和JSON跨网络块边界，支持CRLF及LF。忽略重复seq与非本请求事件；seq缺号、未知事件或非法JSON属于协议错误。EOF前没有终态视为失败，释放界面锁，不将部分回复提交历史。

## 8. 回复与对话历史

后端最终按句末标点（`。！？…`）和换行分段，逗号不切分；旧模型的 `<切分>` 仍兼容，`</切分>` 先剥离。各段strip，过滤空段，最多保留3段（多出的并回第三段），segments必须至少1项。完整原始text不改写，保留原始串供历史与记录使用。聊天气泡以segments为准。

前端对delta增量分段时，缓存文本末尾可能构成分隔串的最长前缀，待下一块补齐再判断。例如 `<切` 不能立即显示；下一块 `分>` 到来时完成一次分段。最终若剩余不完整标记前缀，则按普通文字处理并在检查记录里标记异常，不能悄悄删除用户可见文字；空白整答为EMPTY_REPLY。

response.completed用于校准最终气泡。只有收到request.completed才将本轮user及完整assistant一次性加入成功历史，重放动画不能重复写入。失败时本轮user与部分assistant仍可留在屏幕上但标失败，不进入后续history；用户显式重试时基于失败前成功历史创建新UUID。

## 9. 页面规格

### 9.1 布局

- 左侧聊天区域固定，桌面宽约30%，右侧检索区域约70%；左侧不随右侧轮转移动。
- 右侧只有主题、候选、结果三屏：当前屏清晰居中，前后屏部分露出并模糊；非焦点屏不可点击到内部控件，避免误跳。
- 小屏可上下排列聊天与检索，但仍保持同一数据状态及三屏顺序，不将三个屏同时完整铺开。
- 左侧包含模型选择、RAG开关、新对话、成功／失败气泡、输入与发送。右侧包含阶段状态、候选详情、相似度和最终采用资料。
- 未接到真实分数前显示等待，不随机填数字；来源只读，不提供在线编辑知识库。

### 9.2 状态机

| state | 进入条件 | 可以手动翻屏／发送／改模式吗 |
| --- | --- | --- |
| idle | 初次进入或新对话 | 可发送，翻屏仅限已有结果 |
| running | 点击发送至收到后端终态 | 全部禁止；输入框保留草稿但不发送 |
| draining | 收到request.completed，但展示队列未完成 | 全部禁止 |
| complete | 收到completed且回复已呈现、播放队列清空 | 全部允许 |
| error | HTTP失败、request.error或协议／连接失败 | 允许回看已产生阶段、修改输入及显式重试 |

点击发送的同一前端动作立即锁定，不能等request.started才锁。锁住触摸／鼠标拖动、横向滚轮、方向键、分页点、导航按钮、新对话与模式切换。若动画已结束但后端仍生成，仍是running。

### 9.3 自动推进与时间

topics.ranked使主题屏成为焦点；items.ranked排队进入候选屏；response.started排队进入结果屏。memory.selected只更新候选最终选中态，不另造第四屏。选中资料与回复在结果屏复用。

每次请求从主题屏的等待态开始。其可见起点为request.started呈现时；候选屏可见起点为其取得焦点时。各屏停留至少stage_min_ms，并须已呈现该阶段真实评分／选择动作后才能前进；计算尚未完成不提前滑走。若等待阶段结果已消耗1秒，结果呈现后可开始向下一屏过渡，不再人为睡1秒。实际排序／滑动过渡默认300ms，只有过渡结束才算该动作已呈现。

网络事件即时进入数据存储，只有焦点／排序动作按队列播放。delta即时累计，但右侧进入结果屏前左侧只显示“正在生成”，不抢先露出未来阶段结果；结果屏进入后显示已有文本并接续增量。日志与真实耗时不能使用动画计时。

RAG关只收到skipped：清除上一轮主题／候选／选中资料，明确显示“本轮未检索”，直接进入结果屏，不播放假排序。无命中时仍播放真实主题与候选排名，结果标明“未采用记忆”。

complete后，用户可左右滑回看本轮；新一轮开始清空右侧上轮展示数据。后台标签页节流后返回，队列继续到达终态；错误必须取消遗留播放任务，旧队列不能覆盖新请求。

## 10. 启动、建库和资源

计划扩展run.ps1为check / finetune / index / serve，默认仍是check。当前两种已有命令语义不变，不把serve串进微调预检或自动执行微调。

- index：校验人工corpus和Embedding可用性 → 拿互斥锁 → 批量编码 → 校验并原子写索引 → 释放锁退出。资料或Embedding缺失则失败，不下载模型。
- serve：检查配置、已有Ollama与能力 → 拿运行互斥锁 → 启动HTTP → 本机探测成功后打开浏览器。未配置lora／缺索引是可显示的降级能力，不阻止可用的base/RAG关模式。
- Ollama完全不可达时不自动拉起或停止Ollama；服务可显示错误状态供恢复后重新检查。UI刷新status，不自动发聊天。
- 已有本项目服务占用端口时，脚本确认status协议相符后打开现有页面，不再启动一份；其他程序占用则报端口错误，不误关闭它。
- Ctrl+C仅关闭本项目HTTP及自身请求，不停止Ollama、不改微调进程。
- 模型调用顺序为Embedding完成后再聊天；Embedding请求结束可keep_alive=0卸载，不要求两个模型常驻。

Ollama接入使用GET /api/tags、POST /api/embed和POST /api/chat。base／lora须是实际可加载的聊天模型名称，不能将adapter目录当作模型名；合并、转换、导入及模板匹配是前置工作，单独完成并记录。

## 11. 运行记录

每个受理的请求在output/demo_runs/写UUID.json。先保存临时文件再原子替换，至少包含：schema_version、request_id、终态、请求模式、模型名称/digest、生成参数、索引版本、corpus摘要、原history与实际history、实际query、全部主题／候选、selected_ids/context、完整实际Ollama消息、raw_answer、segments、真实阶段耗时和错误。

RAG关时query=null、排名与选中数组为空、context为空串；不能沿用上一轮记录。失败请求也保存已取得的数据；连接丢失后仍尽力写本地失败记录。

成功生成后先尝试保存记录，再发request.completed。写盘失败可正常展示回复，但log_saved=false、log_error非空，页面显示“回复完成，记录未保存”；不冒充证据已落盘。完整个人数据只落本地，不另传外部服务。

## 12. 可执行验收清单

实现阶段用隔离的假Ollama及小fixture验证协议、排序和动画；最终另跑真实Ollama全链路。模拟分数必须明确标为测试数据，不能成为默认演示的伪造后端。

| 编号 | 条件与操作 | 必须观察到 |
| --- | --- | --- |
| A01 | 每类2条活跃资料离线建库 | 5主题、10条向量、来源可回查，重复查询排名一致 |
| A02 | 修改正文／模型digest／query前缀 | RAG报INDEX_STALE；不发送生成请求 |
| A03 | Embedding零向量、数量／维数不符 | 建库失败且旧索引完整保留；查询失败有终态 |
| A04 | 主题和条目出现精确同分 | 按id稳定排序；界面只格式化，不用四舍五入重排 |
| A05 | 第三主题含全局最高分条目 | 不检索该条目，证明实际范围与两层展示相符 |
| A06 | 门槛以上4条，其中第2条超预算 | 依规则选完整条目；decisions与context一致 |
| A07 | 全部条目低于门槛 | selected=[]，仍生成；没有伪造记忆 |
| A08 | RAG关发送消息 | 0次Embedding；skipped后直接回复；上轮记忆清空 |
| A09 | 查询时模型／索引缺失 | 明确503；lora不回落base；RAG不偷偷关闭 |
| A10 | 模拟后台0.1秒完成 | 三屏按序真实排序，播放结束前各导航入口锁定 |
| A11 | 模拟Embedding慢、生成慢 | 等待态无假分数；已超过最短时间不再多睡1秒 |
| A12 | 后端结束但动画未结束／反之 | 前者draining、后者running，均不能手动翻屏 |
| A13 | delta把中文UTF-8和句末标点/旧切分标记拆在任意网络块 | 不乱码、不露半个旧分隔串、不丢文字，最终segments一致 |
| A14 | EOF无终态、上游超时、空回复或长度截断 | error、明确阶段、解锁、部分回复不进成功history |
| A15 | 双击发送、第二浏览器并发、相同UUID重发 | 前端不重复发；服务端409且只生成一次 |
| A16 | 切模型／RAG、失败后重试、动画重放 | 模式切换清历史；重试用新UUID；历史无重复气泡 |
| A17 | 查看本轮记录与前端卡片、真实请求 | 选中id/context／分数／实际prompt一致，耗时不含动画人为延长 |
| A18 | 日志目录不可写、客户端断开 | log_saved=false或失败记录；不永久占锁，不自动重发 |
| A19 | 从项目外运行serve／index，服务已存在 | 路径正确、启动不重复，不触发训练或下载 |
| A20 | 真实base与聊天LoRA模型，RAG分别开关 | 四模式成功；相同输入与生成设置；真实流式回复及回看可用 |

最终报告逐项列pass/fail/blocked和证据；没有微调模型或人工corpus时，对应验收标blocked，不能用base换名或示例数据标通过。130条微调样本不充当未见检索／聊天测试题。

## 13. 实施顺序与未完成前置

1. 人工确认corpus（5类，每类先少量）及来源；确认Embedding和base模型实际可用。
2. 完成rag索引与排序、Ollama客户端、假服务协议测试。
3. 完成app三接口、真实事件流与记录；先用无动画界面验证链路。
4. 接三屏轮转、模糊焦点、排序过渡和锁定；通过A10—A16。
5. 聊天LoRA完成合并／导入后，核验模型摘要、量化和模板，再完成真实四模式对照。

截至本SPEC撰写，网页服务、人工corpus、Embedding索引和Ollama微调模型导入均未在本轮实现或验证。已有checkpoint和数据保持不变。具体训练完成状态不在本文推断。

## 14. 接口依据

- [Ollama聊天接口](https://docs.ollama.com/api/chat)：messages、stream、think、done及耗时字段。
- [Ollama向量接口](https://docs.ollama.com/api/embed)：批量input、truncate、keep_alive。
- [Ollama模型列表](https://docs.ollama.com/api/tags)：name与digest。
- [选定Embedding模型](https://ollama.com/library/qwen3-embedding:0.6b)。

本文其余路径、事件和状态都是本项目合同，实施时以本机接口实测核验能力；不得为绕过不支持参数而默默换模型或升级环境。

# 第 21 章 综合项目：把「数据→微调→评估→合并→服务→RAG」跑成闭环

第 20 章证明检索能接进服务，但单段跑通不等于项目成立。综合章换一种验收方式：每个结论都必须能指回一条命令、一个产物文件或一组数字；指不回去的，就写「未验证」。

本章把前二十章的碎片串成一条线：从公开演示语料造数据，训 24 步 LoRA，在留出集上评估，合并、起服务、接 RAG，最后用上下文消融回答那个最容易被糊弄过去的问题——**答案对了，功劳该记给谁**。

> **验证边界**：**本机已验证**＝数据生成、24 步训练、覆盖审计、留出集 base/LoRA 评估、合并、adapter 服务、两条 RAG 提问、13 条标题查询的语义检索 Recall@3/MRR、扩展模块前端的浏览器渲染与交互（全部在 2026-12-23 重跑或实测，记录在 `labs\.runs\` 与 `labs\.runtime\` 下）；**未验证**＝GPU/QLoRA 训练、把 adapter 直接接进前端（需 GGUF 烘焙 + `ollama create`）。

## 1. 本章目标

读完并做完本章，你应当能：

- 按「数据 → 微调 → 评估 → 合并 → 服务 → RAG」六段复现全链路，并说出每段的产物文件。
- 用覆盖审计说明「生成 27 条」与「实际训练 24 条 / 8 个条目」差在哪里。
- 读懂留出集上 base 与 LoRA 的 EM / 字符 F1 变化，并说清它证明了什么、没证明什么。
- 用上下文消融把「回答靠上下文」和「回答靠权重」分开。
- 写出一份带验证档位的结论，而不是一句「项目已完成」。

## 2. 原理讲解

### 2.1 闭环六段，各自留下什么

| 段 | 做什么 | 产物 |
| --- | --- | --- |
| 数据 | 从 `extensions/rag/demo/knowledge_base/` 的公开语料，按「事实 + 多种问法」生成训练/留出条目 | `labs\data\rag_aug_train.jsonl`、`rag_aug_valid.jsonl`、`rag_aug_manifest.json` |
| 微调 | 24 步 LoRA，只训低秩增量 | `labs\.runtime\output\qwen25-0.5b-lora-24\`（含训练报告） |
| 评估 | 留出集上跑 base 与 LoRA，算归一化 EM 与字符 F1 | `labs\.runs\eval-qwen24-base.json`、`eval-qwen24-lora.json` |
| 合并 | `merge_and_unload` 把增量写回基座 | 一个新的 merged 目录（可选） |
| 服务 | `serve.py` 暴露 `/health` 与 `/generate` | `http://127.0.0.1:8010` |
| RAG | 检索上下文拼进 prompt，再发 `/generate` | `ask` 的 JSON、索引文件 |

每段都要有「跑过」的物证。没有产物支撑的段落，一律按未验证写。

### 2.2 两个指标：EM 与字符 F1

- **归一化 exact match（EM）**：去掉所有空白后，预测与目标**完全相同**才算 1。极严，格式差一个字就是 0。
- **字符级 F1**：把预测和目标都拆成字符袋，按重合字符数算调和平均。它给「说了半句对」一个分数，但也奖励啰嗦——把目标抄进去再补一堆废话，F1 会很高。

两个指标要一起看：EM 说明「能不能精确复述」，F1 说明「沾了多少边」。只看 F1 容易自我感觉良好。

### 2.3 生成数 ≠ 训练数

`train_chat_lora.py` 按 `max_steps` 顺序采样：每一步取 `rows[step % len(rows)]`。所以：

- 生成 27 行 `rag_aug_train.jsonl`，24 步训练只用到前 24 行；
- 24 步里每个条目恰好出现 3 次，覆盖 8 个条目；
- 第 9 个条目（`preferences-2`）一次都没被取到。

`audit_training_coverage.py` 做的事就是重放这个确定性采样器，把「实际用了哪些行、哪些条目没被用」落成 `train_coverage.json`。不看这个文件，很容易把「造了 27 条」当成「学了 27 条」。

### 2.4 上下文消融：四格对照

消融（ablation）是**只动一个变量**的对照实验。这里动的是「给不给上下文」，固定的是问题、模型与解码方式：

| | 无上下文 | 有上下文 |
| --- | --- | --- |
| base | 泛化建议 / 表示自己没有个人生活 | 从上下文复述事实 |
| LoRA | 同样泛化，口吻更贴近训练数据 | 从上下文复述事实 |

四格里如果「有上下文」全对、「无上下文」全错，就说明回答主要由上下文驱动，而不是权重记住了事实。为了让这个结论站得住，脚本挑了两个**真正没参与 24 步训练**的条目（`identity-1`、`preferences-2`），并且换了训练模板里没出现过的问法。

脚本还顺手做了一个安全检查：用同一段 probe 文本分别跑 base 与 LoRA，比较 logits 的最大绝对差 `max_abs_logit_diff`。差值为 0 说明 adapter 根本没挂上，整个对照无意义；非 0 才说明两组模型确实是两个东西。

### 2.5 「3/8」该怎么写

留出集 8 条里 LoRA 精确命中 3 条，比 base 的 0 条好，但**不能说成「模型学会了知识」**：

- 数据只有 8 个条目、24 步，规模上属于链路验证，不是效果验证；
- 3/8 的另一面是 5/8 仍然没答对，说明注入不稳定；
- 真正的服务场景里，事实主要靠 RAG 上下文提供（见 2.4）。

诚实的写法是：微调改变了「给定上下文时是否愿意照抄」，这一点有 EM 0→3 支撑；「模型记住了事实」没有证据。

## 3. 动手实验

从仓库根进入 `labs`，后面所有命令都在这一层执行：

~~~powershell
cd labs
~~~

解释器用仓库根共享的那份 `.venv`，从 `labs` 看是上一级，写作 `..\.venv\Scripts\python.exe`。

### 3.1 造数据

~~~powershell
..\.venv\Scripts\python.exe scripts\build_rag_dataset_aug.py
~~~

脚本无参数，直接读 `extensions/rag/demo/knowledge_base/`，写出 `data\rag_aug_train.jsonl`、`data\rag_aug_valid.jsonl` 与 `data\rag_aug_manifest.json`。同一事实的所有问法留在同一个 split 里，验证条目不参与训练。

### 3.2 训练 24 步 LoRA

~~~powershell
..\.venv\Scripts\python.exe scripts\train_chat_lora.py --config configs\train_qwen_lora_24steps.json
~~~

配置里 `max_steps=24`、`rank=8`、`alpha=16`、`max_length=128`、`seed=42`，输出目录 `.runtime\output\qwen25-0.5b-lora-24`。若该目录已存在，**不要删除**：把旧目录改名归档（例如加 `-prev` 后缀）再跑，运行记录是证据。

### 3.3 覆盖审计（别跳过这一步）

~~~powershell
..\.venv\Scripts\python.exe scripts\audit_training_coverage.py --config configs\train_qwen_lora_24steps.json
~~~

产物默认写到 `.runtime\output\qwen25-0.5b-lora-24\train_coverage.json`。它不训练、不加载权重，只重放采样器，几秒钟就能拿到「实际用了什么」。

### 3.4 留出集评估：base 与 LoRA 各一次

~~~powershell
..\.venv\Scripts\python.exe scripts\eval_chat.py --model .runtime\models\Qwen2.5-0.5B-Instruct --data data\rag_aug_valid.jsonl --out .runs\eval-qwen24-base.json
..\.venv\Scripts\python.exe scripts\eval_chat.py --model .runtime\models\Qwen2.5-0.5B-Instruct --adapter .runtime\output\qwen25-0.5b-lora-24 --data data\rag_aug_valid.jsonl --out .runs\eval-qwen24-lora.json
~~~

两条都跑 CPU 推理，base 一次约两分钟，LoRA 一次约一分半，属于正常范围。

### 3.5 合并（可选，但要知道边界）

~~~powershell
..\.venv\Scripts\python.exe scripts\merge_lora.py --base .runtime\models\Qwen2.5-0.5B-Instruct --adapter .runtime\output\qwen25-0.5b-lora-24 --out .runtime\models\qwen25-0.5b-lora-24-merged
~~~

合并只改权重数值，不改结构，参数量与基座一致（Qwen2.5-0.5B 为 494,032,768 参数，见第 14 章记录）。脚本拒绝覆盖已存在的输出目录，所以要给**新目录名**——本机现有的 `.runtime\models\Qwen2.5-0.5B-Instruct-merged` 是第 14 章 4 步 adapter 的产物，不能拿来当 24 步的结果。

### 3.6 起服务

用合并后的模型（把 `--model` 换成上一步的目录）：

~~~powershell
..\.venv\Scripts\python.exe scripts\serve.py --model .runtime\models\qwen25-0.5b-lora-24-merged --chat-template --port 8010
~~~

或者不合并，直接挂 adapter（第 20 章用的就是这一种）：

~~~powershell
..\.venv\Scripts\python.exe scripts\serve.py --model .runtime\models\Qwen2.5-0.5B-Instruct --adapter .runtime\output\qwen25-0.5b-lora-24 --chat-template --port 8010
~~~

### 3.7 接上 RAG

~~~powershell
..\.venv\Scripts\python.exe scripts\rag_bridge.py prepare-index --mode semantic
..\.venv\Scripts\python.exe scripts\rag_bridge.py ask --mode semantic --query "我的宠物叫什么名字？" --max-new-tokens 32
..\.venv\Scripts\python.exe scripts\rag_bridge.py ask --mode semantic --query "我的选修课在哪里上课？" --max-new-tokens 32
~~~

`prepare-index --mode semantic` 需要本机 Ollama 与 `qwen3-embedding:0.6b`。搭建细节与字段解释见第 20 章。

### 3.8 上下文消融（归因的关键一步）

~~~powershell
..\.venv\Scripts\python.exe scripts\context_ablation.py
~~~

默认基座 `.runtime\models\Qwen2.5-0.5B-Instruct`、adapter `.runtime\output\qwen25-0.5b-lora-24`，输出 `.runs\context-ablation.json`。只用 8 条推理（2 个模型 × 2 个问题 × 有/无上下文），CPU 上一两分钟。

### 3.9 起扩展模块前端（可选）

~~~powershell
cd ..\extensions\rag
.\run.ps1 -Action serve
~~~

浏览器打开 `http://127.0.0.1:7860`。界面在真实浏览器里已验证可用（2026-12-23：无头 Chrome 截图 + Playwright 完成一次「提问 → 检索 → 生成」全流程，控制台 0 报错）。但要说清：前端走的是 `extensions/rag/app.yaml` 里登记的 Ollama 模型，不是本节服务出来的 adapter；「微调模型直接进前端」需要额外的 GGUF 烘焙与 `ollama create`，本章未做，标未验证。

## 4. 预期输出

### 4.1 数据与覆盖

`build_rag_dataset_aug.py` 打印的 manifest：`train_count=27`、`valid_count=8`、`train_items=9`、`valid_items=4`。

`train_coverage.json` 的关键字段：

~~~json
{
  "generated_rows": 27,
  "generated_items": 9,
  "steps": 24,
  "actually_used_rows": 24,
  "actually_used_items": 8,
  "unused_items": ["preferences-2"]
}
~~~

8 个被用到的条目每个恰好 3 次：`identity-2`、`relationships-1`、`relationships-2`、`experiences-2`、`experiences-3`、`courses-1`、`courses-3`、`preferences-1`。这份分布是后面所有结论的底座：训练只见过 8 个条目。

### 4.2 留出集评估

| 运行 | 归一化 EM | 准确率 | 平均字符 F1 | 耗时 |
| --- | --- | --- | --- | --- |
| base（无 adapter） | 0 / 8 | 0.0 | 0.3012 | 132.102 s |
| LoRA（24 步） | 3 / 8 | 0.375 | 0.6476 | 80.32 s |

对着记录看细节：base 的预测是「称呼是一种用于表达尊敬和尊重的方式……」「日语学习经历是一个复杂的过程……」这类泛化解释，F1 0.30 来自共用汉字；LoRA 在 `identity-1`、`experiences-1` 上出现整句精确复述（F1 = 1.0），但 `courses-2`、`preferences-3` 仍然跑偏。3/8 与 5/8 同时存在，这才是这条记录的真实样子。

### 4.3 RAG 两条问答

| 查询 | 首条上下文 | 回答 | 生成耗时 |
| --- | --- | --- | --- |
| 我的宠物叫什么名字？ | `relationships-1`（宠物：养了一只叫豆子的橘猫） | 根据提供的信息，我的宠物叫豆子。 | 12531.25 ms |
| 我的选修课在哪里上课？ | `courses-1`（在示例楼三层） | 示例楼三层 | 8097.43 ms |

注意 `relationships-1` 与 `courses-1` 都在 24 步训练用到的 8 个条目里。所以这两条**既不能单独归因给微调，也不能单独归因给检索**——这叫「训练集污染了归因」。

### 4.4 上下文消融（归因证据）

`context-ablation.json` 的头部字段：

~~~json
{
  "samples": 8,
  "base_is_clean": true,
  "lora_active_adapter": "default",
  "max_abs_logit_diff": 0.258686,
  "adapter_rank": 8,
  "adapter_target_modules": ["v_proj", "q_proj"]
}
~~~

`max_abs_logit_diff = 0.258686` 非 0，说明 base 与 LoRA 确实是两套权重，对照有效。四格结果：

| 问题（未参与训练的事实） | base 无上下文 | base 有上下文 | LoRA 无上下文 | LoRA 有上下文 |
| --- | --- | --- | --- | --- |
| 别人见到我时应该怎么叫我？（`identity-1`） | 泛化的称呼礼节建议 | 阿岚 | 泛化的称呼建议 | 阿岚 |
| 我周末通常做什么运动？（`preferences-2`） | 表示自己没有个人生活，只能给建议 | 徒步 | 同样表示没有个人生活 | 徒步 |

结论：两个模型在**没有上下文时都给不出事实**，在**给出上下文后都能复述**。回答主要由上下文驱动；微调改变的是「拿到上下文后照抄的意愿与格式」，不是「记住事实」。

### 4.5 语义检索指标（本机已验证，2026-12-23 重跑）

13 条标题查询的 `recall_at_3 = 1.0`、`mrr = 1.0`，记录在 `labs\.runs\semantic-rag-eval-rerun.json`；语义索引为 1024 维、5 主题、13 条目。它只覆盖这 13 个演示条目（查询词就是语料标题），不是通用语义检索基准。

## 5. 验收标准与常见坑

验收（每条都要有产物或命令输出对应）：

- [ ] 能指出六段闭环各自的产物路径，且文件确实存在。
- [ ] `train_coverage.json` 显示 `generated_rows=27`、`actually_used_rows=24`、`actually_used_items=8`、`unused_items=["preferences-2"]`。
- [ ] 留出集记录为 base EM 0/8、F1 0.3012 → LoRA EM 3/8、F1 0.6476，且能在报告里同时写出 5/8 失败的部分。
- [ ] `context-ablation.json` 满足 `base_is_clean=true`、`lora_active_adapter=default`、`max_abs_logit_diff` 非 0。
- [ ] 能复述消融结论：回答主要由上下文驱动，微调改变的是照抄意愿而非事实记忆。
- [ ] 报告明确区分本机已验证、历史记录与未验证（含前端渲染、GPU/QLoRA）。

常见坑（症状 → 原因 → 解法）：

- **`context_ablation.py` 报「Base and LoRA logits are identical」**：症状是脚本直接 `SystemExit`。
  原因：adapter 没挂上，或 `--adapter` 指向了空目录，两组模型其实是同一个。
  解法：确认 `.runtime\output\qwen25-0.5b-lora-24\adapter_model.safetensors` 存在；换 `--adapter` 路径后重跑，别把这个报错当成「微调无效」。
- **训练目录已存在导致训练中止**：症状是输出保护报错或直接退出。
  原因：训练脚本不覆盖既有输出，运行记录被视为证据。
  解法：把旧目录改名归档（`-prev` 后缀），或改配置里的 `output` 换个新目录；**不要删除** `.runtime`。
- **把 27 条当成「学了 27 条」**：症状是报告写「用 27 条数据微调」。
  原因：没看采样器行为，24 步顺序采样只走 24 行、8 个条目。
  解法：以 `train_coverage.json` 的 `actually_used_*` 为准，并写明 `preferences-2` 未被训练。
- **用 3/8 宣称「模型学会了知识」**：症状是结论里出现「已掌握事实」。
  原因：混淆了「给定上下文时的复述」与「参数里的记忆」。
  解法：把 3/8 与消融结论并排写；事实类回答的正确性归给 RAG 上下文。
- **用现有 merged 目录冒充 24 步结果**：症状是服务里的回答与 24 步 adapter 不一致。
  原因：`.runtime\models\Qwen2.5-0.5B-Instruct-merged` 是第 14 章 4 步 adapter 的产物。
  解法：重新用 3.5 的命令合并到新目录，或在报告里标明服务用的是 base + adapter。

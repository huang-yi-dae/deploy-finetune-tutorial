# 第 13 章 评估：exact match、字符 F1 与「复述不等于学会」

> **验证状态**：**本机已验证**。微型随机模型 4 条留出样本、真实 Qwen2.5-0.5B-Instruct 的 8 条隔离验证集（base 与 LoRA 各一轮）均为本机实测；**未验证**的部分是更大测试集、人工评分、置信区间与开放问答——样本量小、任务形式单一，不构成通用能力评测。

第 12 章把对话整理成了可训练的 prompt/response 对，训练跑完之后最直接的问题是「模型变好了吗」。回答它需要两样东西：可重复的打分方式，和一份训练时没见过的样本。

本章只做一件小事——在同一份留出集上把 base 与 LoRA 各跑一遍，然后**逐例**看错在哪里。比分会改善，但改善的含义比数字看起来窄得多，这一点才是本章真正的重点。

## 1. 本章目标

- 说清 exact match 与字符 F1 各自在比较什么，以及在什么情况下会高估或低估。
- 会用 `eval_lab.py` 检查评测链路本身，并正确解读「0/4」这种预期低分。
- 会在同一份 8 条隔离验证集上跑 base 与 LoRA，并保留逐样本 prediction。
- 能指出「给定上下文时的复述改善」为何不能归因为「模型学到了知识」。

## 2. 原理讲解

### 2.1 exact match 与规范化

exact match（精确匹配）是最朴素的对错判定：预测字符串与目标字符串完全相等才算对。它不判断语义，也不给部分分。

直接逐字节比较过于苛刻：多一个空格、句末多一个句号，语义完全正确也会被判错。所以脚本先做**规范化**（normalization），本仓库的实现是 `re.sub(r"\s+", "", text).strip()`：删掉所有空白字符（含换行与制表符）再比较。中文场景下这一步很关键——汉字之间夹不夹空格几乎不影响阅读，却会直接翻转判定。

规范化之后仍然要求标点、语序、用词完全一致，所以 normalized exact match 依旧很**严格**：它适合答案形式固定的任务（标签、抽取字段、短事实句），不适合开放问答。

### 2.2 字符 F1

字符 F1 给出 0–1 之间的连续分数，用来观察「差多远」。脚本的实现是：

- 把预测与目标都先规范化；
- 逐字符统计出现次数，取重合量 `common = Σ_c min(count_pred(c), count_target(c))`；
- `char_f1 = 2 × common / (len_pred + len_target)`。

也就是字符多重集合的调和平均（等价于 Dice 系数）。它有两点必须记住：**字对但顺序错乱照样得分**，所以它衡量的是「用了多少相同的字」而不是「说对了没有」；反过来，短目标句一旦多出解释性文字，分数会迅速掉落。它是诊断工具，不能单独当作质量结论。

### 2.3 留出集与隔离

留出集（holdout set）指训练时完全没有用过的样本。本章用 `data\rag_aug_valid.jsonl`：8 条记录来自 4 个事实、每个事实 2 种问法，`source_id` 分别是 identity-1、experiences-1、courses-2、preferences-3。

同一事实的不同问法必须留在同一 split，否则模型见过其中一种问法，另一种也就不再算「没见过」——第 12 章的 `source_id` 交集检查就是为此。

还要注意生成方式：评估统一用 `do_sample=False`（贪心解码），才能让两次运行的差异来自权重而不是采样噪声。`--max-new-tokens` 是单条预测的长度上限，给得太小会把正确答案截断，指标偏低就变成评测配置的锅，而不是模型的锅。

### 2.4 评测链路本身也要验收

随机初始化的模型输出是乱码，如果评测脚本把 prompt 整段当成预测、或者根本没读到 adapter，分数同样会「低得合理」，错误被掩盖。所以先用一个**已知必然很差**的模型跑一遍：我们要看到 4 条样本都被记录、预测是垃圾、exact_match 为 0。这三件事同时成立，才说明「读数据 → 生成 → 只解码新增 token → 比较 → 落盘」这条链路是通的。

### 2.5 为什么「复述」不等于「学到知识」

本章验证集有一个容易被忽略的性质：**每条 prompt 里都带着目标答案所在的上下文**（形如「上下文：…… / 问题：…… / 请只根据上下文回答」），而且问法模板与训练数据同构。

这意味着模型只要照着上下文摘抄，就能拿高分。于是那组指标能证明的只有一件事：模型更愿意按模板、按上下文直接给出短答案。它不能证明模型记住了这些事实，更不能证明在没有上下文时也能答对。

要区分「抄」和「学会」，必须换问法、去掉上下文再来一次（见 3.4 节的机制探针）。这也是本章反复强调边界的理由：留出集分数是**给定上下文时的复述改善**，不是知识掌握度。

## 3. 动手实验

以下命令都在 labs 目录下执行，第一条先进入目录：

~~~powershell
cd labs
~~~

### 3.1 用随机模型验收评测链路

~~~powershell
..\.venv\Scripts\python.exe scripts\eval_lab.py --model .runtime\models\tiny-llama --adapter .runtime\output\lora-cpu --out .runs\eval-lora.json
Get-Content -Raw -Encoding UTF8 .runs\eval-lora.json
~~~

默认数据是 `data\sft_valid.jsonl`（4 条），默认 `--max-new-tokens 6`。输出里除汇总字段外，每条记录都带 prompt、target、prediction、latency_ms。

### 3.2 同一留出集上跑 base 与 LoRA

~~~powershell
..\.venv\Scripts\python.exe scripts\eval_chat.py --model .runtime\models\Qwen2.5-0.5B-Instruct --data data\rag_aug_valid.jsonl --out .runs\eval-qwen24-base.json --max-new-tokens 32
..\.venv\Scripts\python.exe scripts\eval_chat.py --model .runtime\models\Qwen2.5-0.5B-Instruct --adapter .runtime\output\qwen25-0.5b-lora-24 --data data\rag_aug_valid.jsonl --out .runs\eval-qwen24-lora.json --max-new-tokens 32
~~~

两条命令的差别只有 `--adapter`，其余参数一致——这是能对比的前提。CPU 上 base 一轮约两分钟，别在等待时重复起第二条，两个进程会互相抢核、把耗时也搅乱。

### 3.3 逐例复核失配

汇总分数只告诉你「差多少」，失配原因必须一条条看：

~~~powershell
..\.venv\Scripts\python.exe -c "import json;d=json.load(open('.runs/eval-qwen24-lora.json',encoding='utf-8'));[print(r['source_id'],r['normalized_exact_match'],r['char_f1'],'|',r['prediction'].replace(chr(10),' ')[:40]) for r in d['records']]"
~~~

把 `eval-qwen24-lora.json` 换成 `eval-qwen24-base.json` 就是基座的同一张表。

### 3.4 机制探针：换问法、去掉上下文

~~~powershell
..\.venv\Scripts\python.exe scripts\context_ablation.py
~~~

它挑 2 个未参与训练的条目（identity-1、preferences-2），用与训练不同的问法，分别在「无上下文」与「有上下文」下各生成一次，同时比一次 base 与 LoRA 的探针 logits（`max_abs_logit_diff`），确认 adapter 真的注入了、且干净基座没有被污染。样本只有 2 个条目，只作机制探测，不做统计外推。

## 4. 预期输出

### 4.1 微型模型：低分是预期结果

~~~json
{
  "status": "passed",
  "samples": 4,
  "exact_match": 0,
  "accuracy": 0.0,
  "note": "随机模型准确率预期很低；这里验收评测代码，不宣称模型效果。"
}
~~~

4 条记录全部落盘，`exact_match=0`、`accuracy=0.0`。这里验收的是链路，不是语言能力。

### 4.2 真实 Qwen2.5-0.5B：base 与 24 步 LoRA

| 指标 | base | LoRA（24 步） |
| --- | --- | --- |
| 样本数 | 8 | 8 |
| normalized exact match | **0/8** | **3/8** |
| accuracy | 0.0 | 0.375 |
| mean char F1 | **0.3012** | **0.6476** |
| 总耗时 | **132.102s** | **80.320s** |

脚本输出的字段名是 `normalized_exact_match`（命中条数）、`accuracy`（命中比例）、`mean_char_f1`、`elapsed_seconds`，逐条记录里是 `normalized_exact_match` 与 `char_f1`。

### 4.3 逐例复核：5 条失配长什么样

LoRA 命中的 3 条都是「照上下文抄短句」：identity-1 与 experiences-1 各有一条逐字复述。剩下 5 条失配各有各的原因：

| 样本 | 现象 | 性质 |
| --- | --- | --- |
| identity-1（第 2 种问法） | 只答「本人叫阿岚」，**漏掉助手称呼** | 复述不完整 |
| courses-2（第 1 种问法） | 加了「作业内容应包括具体的问题、答案」等**上下文没有的提交细节** | 无依据补充 |
| courses-2（第 2 种问法） | 把每周交作业说成**每两周**，把期中考核说成**期末** | 事实错误 |
| preferences-3（第 1 种问法） | 基本复述，但加了「阅读与饮食节制」的标题式改写 | 格式漂移 |
| preferences-3（第 2 种问法） | 声称「阅读与饮食是两个不同概念、没有直接联系」并拒答 | 无依据推断 + 拒答 |

把这几条按「不完整 / 编造 / 说反 / 格式漂移 / 拒答」归类，比盯着 0.6476 有用得多：**同一份上下文，模型既会抄对，也会抄错、加料、甚至拒绝使用**。

### 4.4 token 预算观察

目标答案长度是 10–21 tokens。8 条预测中只有两条达到 32 tokens 的上限，所以「失配主要是被截断」这个解释站不住：大多数错答在预算内就已经收尾了。

### 4.5 探针输出

`context_ablation.py` 会打印 `base_is_clean=true`、`lora_active_adapter`、`max_abs_logit_diff`（本机 0.258686）、adapter 的 rank 与 target_modules，以及 8 条生成记录。无上下文时 base 与 LoRA 都给泛化建议或表示「没有个人生活」，有上下文时分别答出「阿岚」与「徒步」。

### 4.6 边界一句话

**8 条样本、4 个事实、模板与训练同构**：`0/8 → 3/8` 只说明「给定上下文时，复述更完整、更贴模板」，不能写成「模型学会了这些知识」，也不能外推到未见问题。

## 5. 验收标准与常见坑

### 验收标准

- [ ] `eval_lab.py` 跑完并生成 `.runs\eval-lora.json`，`samples=4` 与 `data\sft_valid.jsonl` 行数一致。
- [ ] 随机模型输出 `exact_match=0`、`accuracy=0.0`，且 4 条记录的 prediction 都是乱码而非 prompt 原文。
- [ ] base 与 LoRA 两条命令除 `--adapter` 外参数一致，结果各自落盘。
- [ ] 能复述 base 0/8、char F1 0.3012、132.102s 与 LoRA 3/8、char F1 0.6476、80.320s 这六个数字的来源。
- [ ] 至少按「不完整 / 编造 / 说反 / 格式漂移 / 拒答」给 5 条失配分过类。
- [ ] 书面说明中把结论限定为「给定上下文时的复述改善」，不写成「学到知识」或「通用问答提升」。

### 常见坑

| 症状 | 原因 | 解法 |
| --- | --- | --- |
| 分数接近 0 但找不到 bug | 预测里包含了 prompt 整段 | 只解码新增 token（`ids[0, input_len:]`），确认 prediction 不含提问 |
| 目标句被拦腰截断 | `--max-new-tokens` 小于目标长度 | 按目标 token 数留余量（本章 32），并核对有多少条撞上限 |
| 分数好看但没有意义 | 验证集 prompt 自带目标上下文 + 模板同构 | 结论只写「复述改善」；要谈知识就做换问法、去上下文的探针 |
| 两次运行结果不一致 | 开了采样（`temperature>0` 或 `do_sample=True`） | 评估统一贪心解码 |
| 分数虚高 | train 与 valid 共享同一事实的不同问法 | 用 `source_id` 校验 train/valid 交集为空 |
| 把 `char_f1` 当质量指标 | 字符重合对语序、语义不敏感 | 与 exact match、逐例复核一起看 |

### 验证状态重申

**本机已验证**：微型随机模型 4 条、真实 Qwen 8 条 base/LoRA 对照、逐例失配复核、2 条机制探针与 token 预算统计。**未验证**：更大规模测试集、人工评分、置信区间、开放问答与多轮场景；本章所有分数都不能用于外部效果宣称。

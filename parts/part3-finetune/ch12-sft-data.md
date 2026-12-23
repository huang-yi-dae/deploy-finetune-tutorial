# 第 12 章 SFT 数据准备：先检查泄漏，再开始训练

> **本机已验证**。数据校验脚本已运行，行数、schema、去重、泄漏检查均为实测值；数据量小，不构成真实任务数据集。

第 11 章划清了运行预检的边界，接下来需要准备训练材料。SFT（监督微调）是用输入与期望输出成对的数据，让模型学习按指定方式作答。本章采用 JSONL 格式，每行一个独立 JSON 对象，保存 prompt 与 response。

数据能读取不代表数据适合训练。重复 prompt、空值或训练集与验证集交叉，都会让后续指标难以解释。本章先检查这些结构问题并记录哈希，下一章再进入训练循环。

## 1. 本章目标

本章结束后，你应能做到：

- 理解 prompt/response JSONL 的最小数据契约。
- 会检查空值、重复 prompt 与 train/valid 泄漏。
- 理解数据哈希、字符长度统计在复现中的作用。
- 能使用增强集生成脚本扩展数据。

## 2. 原理讲解

### 2.1 Prompt/Response 与 JSONL 格式

Prompt 是提供给模型的输入，response 是希望模型生成的参考答案。JSONL 要求每行一个独立 JSON 对象，不接受 JSON 数组。每行必须且只能包含 prompt 与 response 两个键，值必须是非空字符串。

### 2.2 数据泄漏

数据泄漏指训练与评估之间出现不应共享的样本。如果验证集的 prompt 出现在训练集中，模型可能只是记住答案而非学会泛化。检查方式：计算 train 与 valid 的 prompt 集合交集，必须为空。

### 2.3 SHA-256 哈希与字符长度

SHA-256 为文件内容生成校验指纹，用于确认数据版本一致。字符长度统计帮助发现异常长样本，但不等于 tokenizer 得到的 token 长度。真正的 token 长度受 tokenizer 与 `max_length` 影响。

### 2.4 增强集与同一事实问法

增强集通过对原始问题进行多种问法改写来扩展数据。关键原则：**同一事实的所有问法必须留在同一 split**，避免 train/valid 泄漏。增强脚本使用 `source_id` 标识同一事实，确保 train 与 valid 的 `source_id` 交集为空。

### 2.5 Manifest 文件

Manifest 记录数据集的元信息：文件路径、行数、SHA-256、最大字符长度、检查时间。用于复现与审计。

## 3. 动手实验

从仓库根目录进入 labs 后运行：

~~~powershell
cd labs
..\.venv\Scripts\python.exe scripts\data_lab.py
..\.venv\Scripts\python.exe scripts\data_lab.py --train data\sft_train.jsonl --valid data\sft_valid.jsonl
Get-Content -Encoding UTF8 data\sft_train.jsonl -TotalCount 3
Get-Content -Encoding UTF8 data\sft_valid.jsonl -TotalCount 4
~~~

### 本机实测结果

**默认集**：
- 训练集：**12 条**
- 验证集：**4 条**
- schema 检查：passed
- 去重检查：passed
- train/valid prompt 泄漏检查：passed

**增强集**（如运行增强脚本）：
- 9 个训练条目生成 **27 条**
- 4 个验证条目生成 **8 条**
- 同一事实所有问法留在同一 split
- train/valid `source_id` 交集为空

## 4. 预期输出

### 数据检查输出示例

~~~json
{
  "status": "passed",
  "problems": [],
  "train": {
    "path": "data/sft_train.jsonl",
    "lines": 12,
    "sha256": "abc123...",
    "max_prompt_chars": 156,
    "max_response_chars": 89
  },
  "valid": {
    "path": "data/sft_valid.jsonl",
    "lines": 4,
    "sha256": "def456...",
    "max_prompt_chars": 142,
    "max_response_chars": 76
  },
  "leakage_check": {
    "train_valid_prompt_overlap": 0,
    "status": "passed"
  }
}
~~~

### Manifest 文件示例

检查通过后，脚本可生成 manifest 文件记录数据快照，用于后续复现。

## 5. 验收标准与常见坑

### 验收标准

- [ ] 命令输出 `status=passed`、`problems` 为空数组。
- [ ] train 与 valid 的行数符合当前数据文件（默认 12 / 4）。
- [ ] 两个文件都生成 SHA-256，可用于后续核对。
- [ ] 能解释为什么验证集不能从训练集复制 prompt。
- [ ] 能区分字符长度与 token 长度。
- [ ] 理解增强集的同一事实问法必须在同一 split。

### 常见坑

| 症状 | 原因 | 解法 |
|------|------|------|
| 解析失败 | 多个 JSON 对象写在同一行 | 每行一个独立 JSON 对象 |
| 字段被忽略 | 使用额外字段但未修改校验器 | 严格使用 prompt/response 两个字段 |
| 验证指标虚高 | train/valid prompt 重叠 | 检查跨集合泄漏，移除重复 |
| 增强后泄漏 | 同一事实问法分散到不同 split | 使用 source_id 确保同一 split |
| 过度依赖少量数据 | 用 12 条推断真实微调效果 | 真实任务需要充足数据 |

### 验证状态重申

**本机已验证**：数据校验是既有 CPU 训练与评估链路的前置步骤。默认集 12+4 条、增强集 27+8 条、schema、去重、泄漏检查均为实测值。本章不宣称已建立真实业务数据集。

# 第 14 章 合并与导出：把 adapter 变成独立模型目录

> **验证状态**：合并与独立加载**本机已验证**（微型模型 87,360 参数、真实 Qwen 494,032,768 参数都能脱离 adapter 单独加载）；**GGUF 导出与 Ollama 导入未验证**——扩展模块 RUNBOOK 描述的基座权重与本机训练输出目录已被删除，重新执行前必须先恢复权重。

第 13 章都是在「基座 + adapter」这种两段式加载下做的：先读基座，再挂一个几百 KB 到几百 MB 的增量。这在实验阶段很方便，因为换一个 adapter 就等于换一个模型。

一旦要交给别人用、要打成一个镜像、要让推理框架去加载，两段式就成了负担：目录得同时管，版本必须配对，加载器还得支持 adapter。合并（merge）就是把增量提前算进权重里，换来一个自洽的模型目录，代价是不可逆、也失去热切换能力。本章把这件事做实，并交代导出到 GGUF / Ollama 的边界。

## 1. 本章目标

- 说清 `merge_and_unload` 在权重上做了什么，以及为什么它不可逆。
- 会合并 adapter，并在**不传 `--adapter`** 的情况下独立加载验证。
- 会用参数数量、目录时间戳核对产物与原 base、原 adapter 未被改动。
- 知道 GGUF 导出与 Ollama 导入的完整步骤，并说明本章为何把它标为未验证。

## 2. 原理讲解

### 2.1 LoRA 增量与合并公式

LoRA 训练时冻结原权重 $W_0$，只学两个低秩矩阵：$A \in \mathbb{R}^{r \times d_{in}}$ 与 $B \in \mathbb{R}^{d_{out} \times r}$，其中秩 $r \ll \min(d_{in}, d_{out})$。前向计算用的是

$$W = W_0 + \frac{\alpha}{r} \, B A$$

$\alpha/r$ 是缩放系数（scaling）。合并就是把这个加法**真的算出来**，得到一个和 $W_0$ 同形状的普通权重矩阵。由于 $BA$ 是低秩的，它的秩不超过 $r$，合并在数学上是精确的——不引入近似，也不需要重新训练。

### 2.2 merge_and_unload 做了什么

`merge_lora.py` 的顺序是：按 `--base` 加载基座与 tokenizer → `PeftModel.from_pretrained` 把 adapter 挂上去 → `merge_and_unload()` → `save_pretrained(safe_serialization=True)` 并同时保存 tokenizer。

`merge_and_unload` 的内部动作可以概括成三步：

1. 逐层把 `scaling * B @ A` 加到对应的基座权重上；
2. 删除 `lora_A` / `lora_B` 参数与 LoRA dropout，把 `PeftModel` 折回普通的 transformers 模型；
3. 释放 PEFT 包装层，返回一个可以直接 `save_pretrained` 的对象。

关键后果：产物里**不再有** adapter 权重，也就没有「拆回去」的路径。想换 adapter 只能重新合并一个新目录。safetensors 是一种只存张量、不执行代码的权重格式，配合 `safe_serialization=True` 保存，避免用 pickle 序列化。

脚本还有两条硬约束：输出目录已存在时直接拒绝覆盖（`Refusing to overwrite`），以及全程只读 base 与 adapter，不写回原目录。

### 2.3 三种加载形态怎么取舍

| 形态 | 目录内容 | 加载依赖 | 换模型的成本 | 适用场景 |
| --- | --- | --- | --- | --- |
| 纯 base | 基座权重 + tokenizer | transformers | 换目录 | 对照、回归基线 |
| base + adapter | 基座 + 小增量 | transformers + peft | 只换增量目录 | 实验、多 adapter 并存 |
| merged | 一份完整权重 + tokenizer | 只要 transformers | 换整份权重 | 交付、打包镜像、接推理框架 |

三种形态的显存占用几乎一样（推理时都要把完整权重读进内存），差别在**目录管理**与**加载器兼容性**上。多数推理服务只接受「一个模型目录」，这就是服务端通常选 merged 的原因（第 15 章展开）。

### 2.4 「独立加载验证」到底在验什么

合并命令打印 `status: passed` 只说明保存动作没报错。真正要验的是三件事：

1. **能加载**：不传 `--adapter`，模型目录本身就能被 transformers 读起来；
2. **形状对**：参数数量与基座一致——合并只改数值、不改结构，参数个数必须完全相同；
3. **tokenizer 在**：目录里带 tokenizer 文件，否则别人拿到目录也生成不了。

参数数量是最省事的指纹：微型模型 87,360，真实 Qwen2.5-0.5B 494,032,768。数量不对，说明合并过程弄坏了结构。

### 2.5 为什么导出 GGUF 还要多一步

Ollama 的运行时不吃 Hugging Face 的 safetensors 目录，它要 llama.cpp 的 GGUF 格式。于是完整链路是三步：合并 → 烘焙 GGUF → 写 Modelfile 并导入。

烘焙不是「格式转换器一键搞定」，而是**借基座 GGUF 的骨架重新灌数据**：从基座 GGUF 头部复制超参与 tokenizer、chat template 等 metadata，按基座的张量名与维度重建张量表，再把合并后的 HF 张量逐个写进去。这里有两个已记录的硬约束：

- **一维归一化权重（norm）写 F32，二维线性权重写 F16**。全部写 F16 会让 ggml 在加载或计算时断言失败；
- **Modelfile 的 `TEMPLATE` 必须与训练时的模板对齐**。模板错位会让同一个权重表现为复读、只输出标记或口吻漂移——这不是训练问题，是服务端拼串问题。

**未验证声明**：以上流程的操作记录写在扩展模块 `..\extensions\rag\tools\ollama_import\RUNBOOK.md`。该 RUNBOOK 描述的那份基座权重与本机训练输出目录已被删除，重新执行前需先恢复基座权重并重训 adapter，因此**本章的 GGUF 烘焙与 `ollama create` 导入当前未验证**，本章也不给任何 Ollama 命令输出，只给步骤与检查点。

## 3. 动手实验

以下命令都在 labs 目录下执行：

~~~powershell
cd labs
~~~

### 3.1 合并微型模型

~~~powershell
..\.venv\Scripts\python.exe scripts\merge_lora.py
~~~

不带参数时默认 `--base .runtime\models\tiny-llama`、`--adapter .runtime\output\lora-cpu`、`--out .runtime\models\tiny-llama-merged`。本机该输出目录已存在，直接跑会打印 `Refusing to overwrite`——这是保护，不是失败。想重跑就换个新目录：

~~~powershell
..\.venv\Scripts\python.exe scripts\merge_lora.py --out .runtime\models\tiny-llama-merged-check
~~~

### 3.2 独立加载验证

~~~powershell
..\.venv\Scripts\python.exe scripts\model_lab.py inspect --model .runtime\models\tiny-llama-merged
~~~

注意这里**没有** `--adapter`。能打印出参数与 logits 形状，就说明 merged 目录可以独立使用。

### 3.3 合并真实 Qwen2.5-0.5B

~~~powershell
..\.venv\Scripts\python.exe scripts\merge_lora.py --base .runtime\models\Qwen2.5-0.5B-Instruct --adapter .runtime\output\qwen25-0.5b-lora-24 --out .runtime\models\Qwen2.5-0.5B-Instruct-merged
..\.venv\Scripts\python.exe scripts\model_lab.py inspect --model .runtime\models\Qwen2.5-0.5B-Instruct-merged --text "user: hi"
~~~

第一条在本机同样会遇到已存在的保护；此时跳过合并、直接执行第二条即可——既有产物就是上一次合并的结果。第二条会花十几秒读权重，中途出现 `Loading weights` 进度条属于正常输出。

### 3.4 核对原目录没有被改动

~~~powershell
..\.venv\Scripts\python.exe scripts\model_lab.py inspect --model .runtime\models\Qwen2.5-0.5B-Instruct
Get-ChildItem .runtime\output\qwen25-0.5b-lora-24 | Select-Object Name,Length,LastWriteTime
Get-ChildItem .runtime\models\Qwen2.5-0.5B-Instruct-merged | Select-Object Name,Length
~~~

基座仍能以原参数数量加载、adapter 目录的文件时间戳没有变新，才能说「合并没有就地改权重」。merged 目录里应当有 `model.safetensors`（可能分片）、`config.json` 与 tokenizer 文件，而**不该有** `adapter_config.json`。

### 3.5 GGUF 导出与 Ollama 导入（未验证，仅给检查点）

按 RUNBOOK 的顺序，前置条件是「基座权重 + adapter 都在本机」：

1. 合并成 HF 目录，确认 2.4 节的三项验证通过；
2. 烘焙 GGUF：从基座 GGUF 复制 metadata 与 tokenizer，逐张量写入（norm 用 F32、线性层用 F16）；
3. 写 Modelfile：`TEMPLATE` 对齐训练模板，`FROM` 指向新 GGUF；
4. 导入并自检：模型出现在列表里之后，还必须真发一次生成请求——**能被列出 ≠ 能被推理**。

第 2–4 步在本机当前条件下不可执行（权重已删除），所以本章不提供可复制命令，也不给导入成功/失败的输出。要做这一步，先按 RUNBOOK 恢复权重，再逐条重跑并把结果落盘。

## 4. 预期输出

### 4.1 微型模型合并

~~~json
{
  "status": "passed",
  "output": ".runtime\\models\\tiny-llama-merged",
  "parameters": 87360
}
~~~

`merge_lora.py` 打印的 JSON 只有三个字段：`status`、`output`、`parameters`（JSON 会把路径里的反斜杠转义成两个，属正常输出）。**87,360** 与基座 `tiny-llama` 的参数数量相同，说明结构未变。

### 4.2 独立加载两个产物

微型模型：

~~~json
{
  "parameters": 87360,
  "input_shape": [1, 3],
  "logits_shape": [1, 3, 40],
  "device": "cpu"
}
~~~

真实 Qwen merged 目录：

~~~json
{
  "parameters": 494032768,
  "input_shape": [1, 3],
  "logits_shape": [1, 3, 151936],
  "device": "cpu"
}
~~~

**494,032,768** 参数与基座一致，词表维度 151936 也对得上。两条命令都没有传 `--adapter`，这就是「可独立加载」的直接证据。

### 4.3 数值速查

| 对象 | 参数数量 | 能否不传 adapter 加载 |
| --- | --- | --- |
| `tiny-llama-merged` | **87,360** | 能 |
| `Qwen2.5-0.5B-Instruct-merged` | **494,032,768** | 能 |

### 4.4 拒绝覆盖时的输出

已有输出目录时，`merge_lora.py` 以非零退出并只打印一行 `Refusing to overwrite .runtime\models\...`。它不会删除、不会合并进旧目录，也不会动 base 与 adapter。

## 5. 验收标准与常见坑

### 验收标准

- [ ] 合并命令在**新**输出目录上返回 `status: passed`，并打印 `parameters`。
- [ ] 合并后目录能在不传 `--adapter` 时完成 `model_lab.py inspect`。
- [ ] 参数数量与基座一致：微型 87,360、真实 Qwen 494,032,768。
- [ ] merged 目录里没有 `adapter_config.json`，但有 tokenizer 文件。
- [ ] 原 base 与 adapter 目录的文件未被改写（时间戳未变）。
- [ ] 能说明「合并成功」为什么不等于「效果提升」，以及 GGUF 导入为什么标为未验证。

### 常见坑

| 症状 | 原因 | 解法 |
| --- | --- | --- |
| 命令只输出 `Refusing to overwrite` | 输出目录已存在，脚本拒绝破坏既有产物 | 换 `--out` 新目录，或直接验证既有产物；不要手删目录再重跑 |
| 合并后加载报形状不匹配 | base 与 adapter 不是同一次训练配对（维度、层数、target_modules 不同） | 回到训练记录确认适配器与基座的对应关系，重新训练或换回正确配对 |
| merged 能加载但输出乱码 | 合并本身没错，但基座或 adapter 本身有问题 | 分别用 base+adapter 形态复跑同一 prompt，定位是合并还是权重问题 |
| 参数数量与基座不同 | 保存了未 unload 的 PeftModel，或混入了量化层 | 确认调用 `merge_and_unload()` 后再 `save_pretrained` |
| 把「合并成功」当成「效果达标」 | 合并只做加法，不产生新能力 | 效果要用第 13 章的留出集评估，另开一轮 |
| 照抄 RUNBOOK 直接 `ollama create` | 基座权重与输出目录已删除，RUNBOOK 只是过程记录 | 先恢复权重与 adapter，再执行；本章该段标记为未验证 |

### 验证状态重申

**本机已验证**：两次合并（微型与真实 Qwen）、独立加载、参数数量核对、拒绝覆盖行为、原目录只读。**未验证**：GGUF 烘焙与 Ollama 导入（基座权重与训练输出已删除）、量化版本的合并、多 adapter 同时合并、生产环境打包与分发。

# Ollama 导入聊天 LoRA：失败原因与可复现方案

记录日期：2026-10-31。目标是把 `output/chat_lora_20261029_221542_167`（130 步、1 epoch、PEFT LoRA、r=4、q_proj/v_proj）装进本机 Ollama，并让页面能真实调用。

> 2026-11-06 更新：基座 `models/Qwen3-0.6B/model.safetensors`、`output/ollama_import/`（含 merged 权重、F16 GGUF、adapter 副本）以及 `output/` 下全部 LoRA 训练目录均已按用户要求永久删除。本文的合并与烘焙命令保留作过程记录，重新执行前需先恢复基座权重并重新训练 adapter；已导入 Ollama 的模型不受影响。脚本模板仍在 `tools/ollama_import/`。

## 1. 环境

- Windows 10.0.26200，Ollama **0.15.2**（`ollama --version`）。
- 基座：`qwen3:0.6b`（GGUF Q4_K_M，digest `7df6b6e0...`）。
- 训练产物：`adapter_config.json` + `adapter_model.safetensors`（112 个张量，F32）。
- 项目 `.venv`：torch 2.6.0+cpu、transformers 5.6.0、peft 0.18.1、safetensors 0.8.0。
- 没有安装/升级任何依赖，也没有重新训练或下载模型。

## 2. 为什么不能直接 `ADAPTER`（按实际尝试顺序）

### 2.1 直接指向 safetensors 文件

```powershell
ollama create qwen3-chat-lora:latest -f Modelfile
```

Modelfile：

```text
FROM qwen3:0.6b
ADAPTER output/chat_lora_20261029_221542_167/adapter_model.safetensors
```

效果：

```text
gathering model components
copying file sha256:0a0d...
converting adapter
Error: open adapter_config.json: The system cannot find the file specified.
```

原因：Ollama 的适配器转换器在服务端工作目录找 `adapter_config.json`，且要求适配器文件名匹配 `model*.safetensors`。把 `adapter_model.safetensors` 复制到新目录并改名为 `model.safetensors`、`ADAPTER` 指向目录后，错误变化为：

```text
converting adapter
Error: unsupported architecture
```

原因：0.15.2 内置的 LoRA→GGUF 转换器不支持 Qwen3 架构。

### 2.2 用实验性 safetensors 整模型导入

`ollama create --experimental qwen3-chat-lora ...` 能把合并后的 safetensors 导入成 `model_format=safetensors` 的模型，模型也会出现在 `ollama list`，但运行时：

```text
HTTP 404 {"error":"model \"qwen3-chat-lora:latest\" not found, try pulling it first"}
```

即使另起 `OLLAMA_NEW_ENGINE=true` 的服务（11435 端口）仍是 404。说明 0.15.2 的 safetensors 模型格式不可运行。

### 2.3 手工生成 LoRA GGUF 适配器

按 llama.cpp 的 `adapter.type=lora` 格式自写 GGUF（`output/ollama_import/chat_lora.gguf`，112 张量），`ollama create` 可以成功写入模型，但真正推理时：

```text
HTTP 500 {"error":"failed to initialize model: loras are not yet implemented\n"}
```

原因：0.15.2 的运行时没有实现 LoRA 适配器加载。该版本不能“挂载 adapter”，只能把权重合并进模型。

## 3. 最终可用方案：合并权重后烘焙成新 GGUF

不修改 `models/Qwen3-0.6B`、原 adapter 或旧输出；只写 `output/ollama_import/`。

### 3.1 合并 LoRA

```powershell
cd <项目根目录>
.\.venv\Scripts\python.exe tools\ollama_import\merge_lora.py
```

默认输入：

- 基座：`models/Qwen3-0.6B`
- 适配器：`output/chat_lora_20261029_221542_167`
- 输出：`output/ollama_import/merged_chat_lora/`

脚本用 transformers + peft `merge_and_unload()`，以 bfloat16 保存 `model.safetensors` 与 tokenizer。实际结果：

```text
merged -> output\ollama_import\merged_chat_lora (1192135096 bytes)
```

### 3.2 烘焙 GGUF

```powershell
.\.venv\Scripts\python.exe tools\ollama_import\bake_merged_gguf.py
```

做法：

1. 运行 `ollama show --modelfile qwen3:0.6b`，从 `FROM` 行解析基座 GGUF blob 路径（只读）。
2. 复制基座的 GGUF 头部与全部 metadata（含 Qwen3 超参、分词器、chat template）。
3. 按基座的 311 个张量名/维度重建张量表，把合并后的 HF 张量写入新文件。
4. **1D 归一化权重写 F32，二维线性权重写 F16**。

输出：

```text
wrote output\ollama_import\qwen3-chat-lora-f16.gguf (1509347040 bytes, 311 tensors)
```

踩坑记录：

- 最初所有张量都写 F16。GPU 加载崩溃：`GGML_ASSERT(nb10 % sizeof(src1_t) == 0) failed`；CPU 报 `binary_op: unsupported types: dst: f32, src0: f32, src1: f16`。原因是归一化权重与线性权重混用 F16/F32，和基座的 F32 norm + 量化线性层不一致。改成 norm=F32、权重=F16 后通过。
- 合并模型在 transformers 里能正常回答，说明合并本身正确；GGUF 初版复读是 dtype 问题，不是 LoRA 训练。

### 3.3 用训练时的模板导入

Ollama 基座模板在 `think=false` 时插入 `/no_think`；最终 Modelfile 给 assistant 预填一个空的 `<think></think>` 块。这个空块是对旧 130 步 adapter 实测复读后的**服务端修正，不是训练模板**：LLaMA-Factory 0.9.4/0.9.5 的 `qwen3_nothink` 只在 assistant 头后直接接回复，不插入空 think 块。v1/v2/v3/v3.1 的训练缓存都确认了这一点。新 adapter 烘焙前必须核对训练缓存里的 assistant 头，不能直接套用本模板。最终 Modelfile：

```text
FROM C:\path\to\qwen3-chat-lora-f16.gguf
TEMPLATE """{{ if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}{{ range .Messages }}<|im_start|>{{ .Role }}
{{ .Content }}<|im_end|>
{{ end }}<|im_start|>assistant
<think>

</think>

"""
PARAMETER temperature 0.7
PARAMETER top_p 0.8
PARAMETER top_k 20
PARAMETER num_ctx 4096
```

完整示例见 `tools/ollama_import/Modelfile.template`（把 `FROM` 改成实际 GGUF 路径）。

#### 3.3.1 v2 模板差异核对（2026-11-01）

- v2 50 步训练缓存（240 条）解码后是 `<|im_start|>assistant\n小东西<切分>...`，**没有空 think 块**。
- 四模式评测脚本用 HF `apply_chat_template(enable_thinking=False)`，assistant 头后会多出 `<think>\n\n</think>\n\n`。
- 同一个 v2 adapter、同一个事实型提示（如“某人是谁”）：训练模板下先输出约 140 token 思考再给出答案；空 think 模板下只输出 `<切分>` 并 EOS。
- 旧 130 步 adapter 在两种模板下都能正常短答；差异来自训练量／模板对齐，不是合并或 RAG。
- 结论：v2 adapter 不得按上面的空 think 模板烘焙；先统一训练与推理模板，并补足训练。

```powershell
cd output\ollama_import
ollama create qwen3-chat-lora:latest -f Modelfile.merged
```

实际输出：

```text
parsing GGUF
using existing layer sha256:e34febc9...
creating new layer sha256:685e3450...
writing manifest
success
```

### 3.4 验证

```powershell
ollama list
ollama show qwen3-chat-lora:latest
```

实际结果：`qwen3-chat-lora:latest` 约 1.5 GB；`ollama show` 显示 architecture `qwen3`、context 40960。

用默认 11434 服务直接请求：

```powershell
.\.venv\Scripts\python.exe -c "..."   # 见第 4 节脚本
```

实际效果：

- 输入“你好，请用一句话打招呼。”→ `你好！`，`done_reason=stop`。
- 输入“我最喜欢什么书？”→ 一段完整的《小王子》回答，`done_reason=stop`。
- 模板未修正前同一模型会持续复读并撞到长度上限；修正后自然结束。

## 4. 应用四模式实测（真实 Ollama）

`app.yaml` 已改为：

```yaml
models:
  lora: qwen3-chat-lora:latest
```

用真实 `/api/chat` 跑 base/LoRA × RAG 开/关，全部 `request.completed`、`log_saved=true`：

| 模式 | 流式 delta | 总耗时 | 结果 |
| --- | --- | --- | --- |
| base + RAG 开 | 13 | 3750 ms | `你好！有什么可以帮到你的吗？` |
| base + RAG 关 | 13 | 235 ms | 同上，无检索事件 |
| LoRA + RAG 开 | 10 | 406 ms | `你好！` + `有什么事吗？`（两段） |
| LoRA + RAG 关 | 10 | 235 ms | `你好！` + `有什么事吗？`（两段） |

证据文件：`output/acceptance/chat_{base,lora}_rag_{on,off}.sse`。

## 5. 复现清单

1. 确认 Ollama 0.15.2、基座 `qwen3:0.6b` 存在。
2. `merge_lora.py` → 生成 merged safetensors。
3. `bake_merged_gguf.py` → 生成 F16/F32 GGUF。
4. 按 `Modelfile.template` 写 `FROM` 为实际 GGUF 路径，`ollama create`。
5. `ollama run qwen3-chat-lora:latest` 或应用四模式验证；若复读，先检查 TEMPLATE 是否为空 `<think></think>` 块。
6. 若换 Ollama 版本，先重新验证 `ADAPTER`/safetensors 路径；0.15.2 的结论不能直接套到新版本。

## 6. 清理与注意

- 诊断用的临时服务 11435/11436 已停止，不常驻。
- `output/ollama_import/` 已于 2026-11-06 永久删除；本文命令仅作重建记录，重新执行前需恢复基座权重并重新训练 adapter。
- 合并后的 GGUF 是“已烘焙 LoRA 的完整模型”，不是可拆卸 adapter；`ollama rm qwen3-chat-lora:latest` 可撤销本机导入。
- 原始 adapter、基座权重与旧 LoRA 训练输出已按用户要求删除；删除前未改写其内容，已导入 Ollama 的模型不受影响。

## 7. 三个主题实验 adapter 导入（2026-11-03）

网页下拉框现在包含旧 LoRA 和三个实验模型。三者都未过风格门槛，只作对照，不是默认或已验收模型。下表 adapter 路径为历史训练产物，均已删除。

| 下拉别名 | Ollama 模型 | adapter |
| --- | --- | --- |
| `v31` | `qwen3-chat-v31:latest` | `output/chat_lora_20261101_182826_887` |
| `retrieval` | `qwen3-chat-retrieval:latest` | `output/chat_lora_20261101_222307_666` |
| `multiturn` | `qwen3-chat-multiturn:latest` | `output/chat_lora_20261102_021456_997` |

每个 adapter 的命令形状：

```powershell
.\.venv\Scripts\python.exe tools\ollama_import\merge_lora.py `
  --adapter output\chat_lora_20261101_182826_887 `
  --out output\ollama_import\merged_v31
.\.venv\Scripts\python.exe tools\ollama_import\bake_merged_gguf.py `
  --merged output\ollama_import\merged_v31\model.safetensors `
  --out output\ollama_import\qwen3-chat-v31-f16.gguf
ollama create qwen3-chat-v31:latest -f output/ollama_import/Modelfile.v31
```

模板与评测时的 served 空 think 模板一致：assistant 头后是 `<think>\n\n</think>\n\n`；没有复用 v2 的训练模板。三个模型各跑 3 条留出题，结果均非空、无 `<think>`/推理残留/`<切分>` 标记，`done_reason=stop`，证据 `output/acceptance/ollama_variants/smoke.json`。真实 app 路由与 multiturn+RAG 证据 `output/acceptance/ollama_variants/app_smoke.json`。

中间产物 `merged_v31`、`merged_retrieval`、`merged_multiturn` 和三个 F16 GGUF 已于 2026-11-06 随 `output/ollama_import/` 永久删除；上面的命令仅作重建记录，已导入 Ollama 的三个实验模型不受影响。

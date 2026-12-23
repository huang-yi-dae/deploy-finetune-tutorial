# BLOCKED

## 阻塞项

1. **knowledge_base/corpus.json 已匿名化，但仍是待人工确认候选**
   - 现状：33 条 active 条目已统一为匿名称呼与地点代号，逐条保留 `knowledge_base/raw/` 文件与行号；索引已重建。尚未由数据所有者逐条确认。
   - 影响：检索与页面可以使用该索引，但 README/报告只称“候选语料”，不称“已确认知识库”。
   - 解除条件：人工逐条确认/删除/改写后，重新生成 manifest 与索引。

2. **没有完整验证/测试划分**
   - 现状：已有 10 条留出风格题（`output/acceptance/v3_style/style_prompts.json`）、10 条检索题（`theme_retrieval/retrieval_prompts.json`）、10 条多轮题（`theme_multiturn/multiturn_prompts.json`），但没有完整的 validation/test split；事实问答仍需 base+RAG 单独评价。
   - 影响：结论只覆盖这些固定题，不能宣称泛化能力；不能用训练样本冒充未见评价。
   - 解除条件：补充更多未见题和事实题，分别保留逐条输出。

3. **v3.1 风格评测未通过，主题 epoch 仍在实验**
   - 现状：v3.1 60 步/1 epoch 已完成（`output/chat_lora_20261101_182826_887`），served 模板下无 `<think>`/推理残留/标记/空回复/客服腔，但平均 8.7 字、最短 3 字、回声 3/10，`pass_auto=false`。检索 epoch（`output/chat_lora_20261101_222307_666`）：检索 10/10、forbidden 0，但风格 7.3 字/最短 2/回声 4、多轮 4/10。多轮 epoch（`output/chat_lora_20261102_021456_997`）：多轮 6/10、回声 1，但检索 7/10、风格 9.0 字/最短 3/回声 3。三者都有强项，没有一个全过门槛。
   - 影响：v3.1、检索、多轮 adapter 已烘焙为 `qwen3-chat-v31/retrieval/multiturn` 并在网页下拉框以“实验版 · 未过门”提供选择；三者均未全过门槛，因此不是默认模型、不视为已验收。阻塞点是质量验收，不再是导入。
   - 解除条件：某个 adapter 用 served 模板同时通过风格/检索/多轮门槛，且人工看过逐条输出，才可去掉实验标记并考虑设为默认。

## 非阻塞说明

- A01—A20 已按 SPEC 验证；A20 四模式（base/LoRA × RAG 开/关）均用真实 Ollama 跑通，见 `output/acceptance/acceptance_report.md`。
- 聊天 LoRA 已导入为 `qwen3-chat-lora:latest`。它是合并权重后烘焙的 GGUF，不是可拆卸 adapter；Ollama 0.15.2 不支持直接挂载 LoRA，原因与复现步骤见 `tools/ollama_import/RUNBOOK.md`。v3.1 与两个主题实验也以同样方式导入为 `qwen3-chat-v31/retrieval/multiturn`，但仅作为实验项可选，默认仍是 base；三者都未通过验收。
- 语料确认与测试划分之外的检查无阻塞。

# 第 14 章自测题：RAG 桥接

> 验证边界：**本机已验证**hash 索引与 RAG hash bridge；**未验证**ollama embedding、真实文档问答质量和检索指标。

**真实模型补充**：Ollama qwen3-embedding:0.6b 对 13 条标题查询 Recall@3/MRR 均 1.0；宠物与选修课两条服务问答的事实都参与过训练，不能单独归因于微调或检索。真正未训练的 identity-1 与 preferences-2、不同问法的上下文对照显示，干净 base 与 LoRA 都主要在给定上下文时答对。

## 自测题 1：hash 模式的 RAG bridge 如何衔接检索与生成？

**参考答案**：prepare-index 读取 `extensions/rag/demo/knowledge_base` 的公开演示语料，使用 hash embedding 构建索引并写入 .runtime/rag-index/index.json。ask 先检索 topic 与 item，按 context_budget 拼接上下文，再通过 HTTP 调用本地 /generate。输出包含 selected_ids、context、answer 和 embedding_mode=hash。

**评分点**：
- 索引来源与输出文件（2 分）。
- 检索、上下文拼接、HTTP 生成顺序（3 分）。

## 自测题 2：ask 成功的最小证据是什么？

**参考答案**：应确认 prepare-index 生成 index.json；ask 返回非空 selected_ids 与 context；请求确实到达本地 /generate，并返回 answer 与 latency_ms。若服务未启动或索引与查询模式不一致，应能定位到连接或向量空间错误，而不是只看到最终答案。

**评分点**：
- 索引文件存在（1 分）。
- selected_ids 与 context 非空（2 分）。
- 确认经过 /generate 并返回 answer/latency_ms（2 分）。

## 自测题 3：为什么 hash embedding 不能证明语义检索质量？

**参考答案**：hash 模式把 token 通过 SHA-256 分桶构造成 128 维向量，完全离线且便于接线测试，但向量不具备可靠语义泛化。命中结果可能来自字面重合，不能代表同义表达或真实文档问答效果。检索质量需要语义 embedding、标注查询和召回/排序指标评估。

**评分点**：
- 解释 hash 向量构造（2 分）。
- 明确只验证接线（2 分）。
- 提出语义 embedding 与检索指标（1 分）。

## 自测题 4：索引、查询和上下文预算有哪些常见坑？

**参考答案**：索引用 hash 而查询改成 ollama 会导致向量空间不一致；上下文拼接过长会挤占生成空间；未启动服务会使 ask 失败；`extensions/rag/demo` 语料缺失时索引无法独立准备。应保持 mode 一致、检查 context_budget 与 max_new_tokens，并保留 selected_ids 以便排查检索来源。

**评分点**：
- 索引/查询模式一致性（2 分）。
- 上下文预算与服务依赖（2 分）。
- 保留检索证据（1 分）。

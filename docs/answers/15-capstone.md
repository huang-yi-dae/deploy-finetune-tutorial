# 第 15 章自测题：综合实验

> 验证边界：**本机已验证**环境、推理、CPU LoRA、评估、合并、动态 int8、HTTP、单请求 SSE、并发/断连压测与 hash RAG；**结构验证**QLoRA 配置；**未验证**GPU/QLoRA 训练、生产级取消语义与 ollama RAG。

**真实模型补充**：Capstone 生成 27 条训练、8 条隔离验证，但 24 步实际只用 24 条/8 训练条目；exact match 0/8→3/8、char F1 0.3012→0.6476 只说明给定上下文复述改善。语义 RAG Recall@3=1.0 仅覆盖标题查询，服务问答事实已训练，需结合上下文消融解释。

## 自测题 1：综合实验的证据链应包含哪些关键产物？

**参考答案**：环境证据是 .runs/environment.json；数据证据是 data_lab.py、rag_aug_manifest.json 与 source_id 隔离检查；训练证据是 train_report.json 和 train_coverage.json；评估证据是 .runs/eval-lora.json、eval-qwen24-base/lora.json 与 context-ablation.json；部署证据是 merged 模型目录或 24 步 adapter 服务；量化证据是 max_abs_logit_error 和两组延迟；服务证据是 /health、/generate 与 SSE；RAG 证据是 hash/semantic 索引、selected_ids、context 与 answer。

**评分点**：
- 环境、训练、评估、merged 四类产物（3 分）。
- 量化、HTTP/SSE、RAG 证据（3 分）。
- 说明每类证据对应真实步骤（1 分）。

## 自测题 2：综合报告中哪些数值必须准确对应？

**参考答案**：训练 loss 应从 3.690168 降至 3.609772，steps=4、backend=cpu，参数为 2048/89408；评估 samples=4、exact_match=0/4；动态 int8 max logit error=0.012733，fp32 平均 13.711ms、int8 平均 18.745ms。数值必须带上下文，不能把随机模型的 0/4 宣传为效果结论。

**评分点**：
- 训练 loss 与参数量（2 分）。
- 评估 0/4（1 分）。
- 量化误差与延迟（2 分）。
- 正确解释随机模型结果（1 分）。

## 自测题 3：如何给最终结论标注验证状态？

**参考答案**：CPU 主线、单请求 SSE、并发/断连压测、hash/semantic RAG 写“本机已验证”；QLoRA 配置预检写“结构验证”；GPU/QLoRA 训练、生产级取消语义与通用语义基准写“未验证”。本轮 GPU 尝试下载未完成，应保留停止记录，不能用预检通过替代训练通过。

**评分点**：
- 正确使用三类状态标签（3 分）。
- 不把 QLoRA 结构验证写成跑通（2 分）。
- 为后续 GPU 结果保留证据入口（1 分）。

## 自测题 4：为什么不能在有产物的项目里直接删除 .runtime 重跑 smoke？

**参考答案**：train_lora.py 与 merge_lora.py 拒绝覆盖既有输出，这是保护证据的设计。直接删除 .runtime 会丢失训练、评估和模型产物，破坏可追溯性。正确做法是在干净副本运行完整 run_smoke.ps1，或在当前项目逐项复查已有报告和目录。

**评分点**：
- 解释覆盖保护（2 分）。
- 说明删除产物破坏证据链（2 分）。
- 提出干净副本或逐项复查（1 分）。

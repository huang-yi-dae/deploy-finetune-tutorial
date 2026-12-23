# 第 01 章自测题：推理基线

> 验证边界：**本机已验证**prepare、inspect、generate 的离线 CPU 链路；模型为随机初始化，**未验证**任何中文理解、问答或预训练模型效果。

## 自测题 1：prepare 创建了什么？为什么输出不通顺是正常的？

**参考答案**：prepare 使用固定种子创建 WordLevel tokenizer 和两层微型 Llama，写入模型、tokenizer 与 PROVENANCE.json，并标记 pretrained=false。它不下载预训练权重，因此生成文本不通顺是预期现象。该实验只验证“输入 → token id → 前向 → logits → 解码”的计算链路。

**评分点**：
- 说明是随机初始化微型模型（2 分）。
- 提到 tokenizer、模型和 PROVENANCE.json（2 分）。
- 明确不通顺不代表链路失败，也不代表语言能力（1 分）。

## 自测题 2：input_ids、attention_mask 和 logits 分别是什么？

**参考答案**：input_ids 是 tokenizer 编码后的整数序列；attention_mask 标记哪些位置是有效 token；logits 是模型在每个位置、词表各 token 上的未归一化分数，形状为 [batch, sequence, vocab]。最后一维应等于词表大小。

**评分点**：
- 正确解释 input_ids（1 分）。
- 正确解释 attention_mask（1 分）。
- 正确解释 logits 及形状（2 分）。
- 提到最后一维等于 vocab（1 分）。

## 自测题 3：如何验收一次离线推理？

**参考答案**：运行 prepare 后检查 random-init 提示和产物；运行 inspect，确认退出码为 0、device=cpu、参数量与 logits 形状合理；运行 generate，确认能返回解码文本且无需网络。若模型目录已存在，可跳过 prepare，避免无谓覆盖。

**评分点**：
- 列出 prepare/inspect/generate 三步（2 分）。
- 检查 CPU 设备与 logits 形状（2 分）。
- 检查生成文本和离线属性（1 分）。

## 自测题 4：为什么不能用本章模型评价中文理解或问答质量？

**参考答案**：因为模型是随机初始化、词表仅 40、层数和隐藏维度很小，且没有经过真实语料训练。它只用于验证代码路径。评价语言能力需要合适的预训练或微调模型、代表性数据和多维度指标，不能从随机输出推断教程或方法失效。

**评分点**：
- 指出随机权重与非真实语料（2 分）。
- 说明微型结构只验证计算链路（2 分）。
- 提出真实评测需要合适模型、数据和指标（1 分）。

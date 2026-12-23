# 第 13 章自测题：合并与部署

> 验证边界：**本机已验证**LoRA 合并、merged inspect 与 FastAPI health/generate；**未验证**生产级服务、鉴权和弹性扩缩容。

**真实模型补充**：Qwen merged 模型 494,032,768 参数可独立加载，/health 与 chat template 生成已跑通；生成耗时 24.63s，但 LoRA 解释错误，链路成功不代表知识正确。

## 自测题 1：merge_and_unload 做了什么？

**参考答案**：merge_lora.py 先加载匹配的 base model 与 PEFT adapter，再调用 merge_and_unload 将 LoRA 增量合并回基座权重，最后保存完整模型与 tokenizer。合并后无需再传 --adapter 即可加载。脚本不会修改原 base 或 adapter，也不执行 int8 或 QLoRA 量化。

**评分点**：
- 说明 base + adapter 匹配加载（2 分）。
- 解释增量合并回基座（2 分）。
- 说明不修改原产物、不自动量化（1 分）。

## 自测题 2：合并后的验收产物和命令是什么？

**参考答案**：在新输出目录运行 merge_lora.py，应返回 status=passed，并生成 safetensors、配置与 tokenizer。随后使用 model_lab.py inspect --model .runtime/models/tiny-llama-merged，不传 --adapter 也应成功。若输出目录已存在，脚本拒绝覆盖；应检查既有产物而不是直接删除。

**评分点**：
- status=passed 与模型文件（2 分）。
- 无 adapter 的 inspect（2 分）。
- 理解覆盖保护（1 分）。

## 自测题 3：merged 与 adapter 两种部署方式如何取舍？

**参考答案**：merged 模型加载简单、可独立分发，适合不需要动态切换适配器的场景，但失去小 adapter 的存储与分发优势。adapter 模式便于切换多个任务，却必须同时管理基座、tokenizer 和匹配关系。选择取决于部署规模、切换需求和运维复杂度。

**评分点**：
- merged 的独立加载优势（2 分）。
- adapter 的切换与基座管理要求（2 分）。
- 结合场景取舍（1 分）。

## 自测题 4：合并成功是否代表模型效果提升或生产就绪？

**参考答案**：不代表。合并只验证参数整合与保存加载链路，效果仍需独立评估。FastAPI 当前是回环地址教学服务，缺少完整鉴权、限流、审计、监控和容量规划。部署验收应分别记录模型效果、接口功能、安全与运维能力，不能把合并成功外推为生产可用。

**评分点**：
- 区分合并与效果（2 分）。
- 列出生产安全/运维缺口（2 分）。
- 强调分层验收（1 分）。

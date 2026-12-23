# 第 11 章自测题：QLoRA

> 验证边界：**结构验证**配置字段与预检行为；**未验证**QLoRA 权重加载、4bit 反向传播、训练收敛与部署。GPU 尝试结果由主 Agent 后续更新，本题集不宣称已跑通。

**执行边界补充**：train_qlora.py 已实现真实 4bit 训练路径，但未执行；只有 GPU 安装验证通过并产生 loss/peak memory 报告后才能升级状态。

## 自测题 1：QLoRA 的核心思想是什么？

**参考答案**：QLoRA 将基座权重量化为 4bit 以降低权重显存，同时只训练少量 LoRA 参数。它不等于“所有显存都变为四分之一”，因为激活、KV cache、梯度、优化器状态和临时 workspace 仍然存在。核心目标是让大模型微调在有限显存下更可行。

**评分点**：
- 4bit 基座与 LoRA 训练（3 分）。
- 说明其他显存项仍存在（2 分）。

## 自测题 2：train_qlora_24gb.json 中关键字段分别表示什么？

**参考答案**：load_in_4bit=true 表示以 4bit 加载基座；quantization_nf4=true 表示使用 NF4；double_quant=true 表示进一步量化量化常数；bnb_4bit_quant_type=nf4 指定 NF4 类型；gradient_checkpointing=true 用重计算换激活显存。它们共同描述目标训练结构，不代表已经执行。

**评分点**：
- 解释 load_in_4bit 与 NF4（2 分）。
- 解释 double_quant（1 分）。
- 解释 gradient checkpointing 的时空取舍（2 分）。

## 自测题 3：为什么不能把该配置直接交给 train_lora.py 代替 QLoRA？

**参考答案**：当前 train_lora.py 只创建普通 LoraConfig，不读取或实现 4bit 加载、NF4、double quant 与梯度检查点。直接运行会忽略量化字段，且配置中的模型路径可能指向未下载权重。因此结构预检通过不能替代训练器实现和真实运行验收。

**评分点**：
- 指出训练器只支持普通 LoRA（3 分）。
- 说明量化字段会被忽略（1 分）。
- 强调结构验证不等于训练成功（1 分）。

## 自测题 4：当前 QLoRA 结论应如何表述？

**参考答案**：应写成“配置结构验证通过；QLoRA 执行未验证”。当前 CPU torch 无可用 CUDA，Windows bitsandbytes 兼容性、GPU 权重加载、反向传播、显存峰值和收敛均未验证。云端尝试前必须确认 CUDA torch、bitsandbytes、驱动、模型文件和目标显存；GPU 尝试结果等待后续实测更新。

**评分点**：
- 使用“结构验证/未验证”标签（2 分）。
- 列出运行前置条件（2 分）。
- 不虚构 GPU/QLoRA 成功（1 分）。

# 第 07 章自测题：GPU 与 QLoRA 预检

> 验证边界：**结构验证**配置字段与预检脚本行为；**未验证**本机 CUDA、Windows bitsandbytes、GPU QLoRA 训练。GPU 尝试结果由主 Agent 后续更新，本题集不写“已跑通”。

**安装指引补充**：本轮 CUDA torch 下载未完成并清理环境；用户网络空闲时按 docs/GPU分阶段安装.md 先装 torch、验证 CUDA，再装 bitsandbytes。

## 自测题 1：普通预检和 --require-ready 有什么区别？

**参考答案**：普通 qlora_preflight 检查配置键和值是否完整，例如 load_in_4bit、quantization_nf4、double_quant、bnb_4bit_quant_type=nf4、gradient_checkpointing，并读取 CUDA 与 bitsandbytes 状态。--require-ready 还要求 CUDA 和 bitsandbytes 同时就绪。两者都不加载模型或执行训练。

**评分点**：
- 普通预检验证结构（2 分）。
- require-ready 增加运行时就绪要求（2 分）。
- 说明都不执行训练（1 分）。

## 自测题 2：structure_valid 能证明什么？

**参考答案**：它只能证明配置文件包含预期字段且字段值符合脚本规则，输出 verification=结构验证。它不能证明模型能下载、4bit 权重能加载、反向传播能执行、显存足够或训练收敛。结构通过是运行前的必要条件，不是训练成功证据。

**评分点**：
- 明确结构验证含义（2 分）。
- 列出加载、反向、显存、收敛等未覆盖项（2 分）。
- 不把结构通过写成训练通过（1 分）。

## 自测题 3：为什么 --require-ready 在当前环境应失败？

**参考答案**：当前 torch 是 CPU 构建，torch.cuda.is_available() 为 false，且 Windows 上 bitsandbytes 支持与兼容性尚未验证。因此 runtime_ready=false，--require-ready 应非零退出。这个失败暴露真实边界，不应通过伪造 CUDA 状态或忽略退出码绕过。

**评分点**：
- 指出 CPU torch/CUDA 不可用（2 分）。
- 指出 bitsandbytes 未就绪（2 分）。
- 强调保留预期失败证据（1 分）。

## 自测题 4：正式尝试 GPU/QLoRA 前应检查什么？

**参考答案**：应确认目标 GPU 型号与显存、驱动、CUDA 版 torch、bitsandbytes 安装与兼容性、模型文件可用性、24GB 配置是否适配目标卡，以及训练器是否真正实现 4bit 加载和梯度检查点。当前 8GB Laptop GPU 不能直接套用 24GB 配置；GPU 尝试结果需由后续实测更新。

**评分点**：
- 列出驱动/CUDA torch/bitsandbytes（2 分）。
- 检查模型、显存和训练器支持（2 分）。
- 明确 8GB 与 24GB 配置边界（1 分）。

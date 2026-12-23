# RAG 拓展模块

当前版本：v0.33.7（唯一来源是 `app.py` 的 `APP_VERSION`；`/api/status` 与页面状态行会显示它，`tests/test_app.py` 会比对这里）。

本仓库的 RAG 拓展模块：一个跑在本机 Ollama 上的检索增强聊天服务，自带前端界面。它是教程毕业项目 Part 6 的落地工程，也可以单独跑。

## 它是什么

- **服务**：Python 标准库 `http.server` + SSE 流式输出，不引入 Flask/FastAPI/uvicorn。
- **检索**：固定 `qwen3-embedding:0.6b`，两层余弦检索（先主题、再条目）+ 阈值与预算筛选，不接 reranker。
- **生成**：真实调用本机 Ollama，不做假回复、不伪造耗时。
- **前端**：`web/index.html` 单页 + 三个可 Node 直测的模块（`capabilities.js`、`protocol.js`、`segmentation.js`）。
- **LoRA 产物**：提供「合并权重 → 烘焍 GGUF → `ollama create`」的复现脚本与踩坑记录（见 `docs/` 与 `tools/ollama_import/`）。

## 怎么跑

依赖：本机已装并启动 Ollama，已拉取：

```powershell
ollama pull qwen3:0.6b
ollama pull qwen3-embedding:0.6b
```

解释器用**仓库根的那份 `.venv`**（本模块不单独建 venv）。`run.ps1` 先在模块目录找 `.venv`，找不到就向上逐级找；都没有时直接报错并退出 1。

```powershell
cd extensions\rag
.\run.ps1 -Action check      # 数据体检，不启动服务
.\run.ps1 -Action index      # 校验 corpus 并建索引
.\run.ps1 -Action serve      # 起服务，就绪后打开 http://127.0.0.1:7860
.\run.ps1 -Action serve -NoBrowser   # 只起服务，不开浏览器
```

端口从 `app.yaml` 读。端口被其他程序占用时脚本只报错（退出码 4），不会去停对方的进程。

## 目录

```text
extensions/rag/
├── app.py                 HTTP 服务 + SSE + 静态资源 + 配置装载
├── rag.py                 语料校验、两层检索、索引原子写
├── ollama_client.py       Ollama HTTP 客户端
├── check_data.py          训练前数据体检
├── app.yaml               服务与检索配置
├── finetune.yaml          LLaMA-Factory 训练配置
├── run.ps1                启动入口：check / index / serve / finetune
├── requirements.txt       运行时 + 测试依赖
├── requirements-train.txt 合并 / 烘焙 / 训练依赖
├── web/                   前端（index.html + capabilities.js + protocol.js + segmentation.js）
├── demo/                  公开演示语料（全部为自编合成内容）
├── tests/                 测试与 fixtures（全部用合成假上游，不访问网络）
├── tools/ollama_import/   合并权重与烘焍 GGUF 的脚本与 RUNBOOK
└── docs/                  旧工程文档：SPEC / DESIGN / PROGRESS / BLOCKED
```

下列目录**不入库**，只存在本机：`data/`（真实人工微调数据）、`knowledge_base/`（个人真实聊天快照，隐私）、`models/`（权重）、`output/`（训练与评测产物）。

## 测试

```powershell
cd extensions\rag
.\..\..\.venv\Scripts\python.exe -m pytest tests -q
node --test tests/test_capabilities.js tests/test_protocol.js tests/test_protocol_payload.js tests/test_segmentation.js
```

CI 也跑这两套，工作目录固定为 `extensions/rag`（见仓库根的 `.github/workflows/ci.yml`）。需要本机 Ollama 与模型的步骤在 CI 里显式跳过，不假装跑过。

## 归档文档

| 文件 | 内容 |
|---|---|
| `docs/SPEC.md` | 接口与数据契约、字段定义 |
| `docs/DESIGN.md` | 架构与设计取舍 |
| `docs/PROGRESS.md` | 历史进展记录 |
| `docs/BLOCKED.md` | 遗留阻塞项 |
| `tools/ollama_import/RUNBOOK.md` | 合并与烘焍 GGUF 的过程记录（产物已删除，重跑前需先恢复权重，**当前未验证**） |

## 验证边界

后端契约、静态资源解析、检索与生成链路在本机已验证；**前端界面的浏览器渲染未验证**（只验证了后端契约与 `resolve_static` 的越界防护）。
